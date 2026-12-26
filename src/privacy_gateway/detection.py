import hashlib
import json
import os
import re
import threading
from bisect import bisect_left
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

from .assets import sha256, verify_model
from .errors import GatewayError, require
from .recognizers import ENGLISH_ID_LABELS, english_context, model_bounds, structured_spans

LABELS = {
    "person": "PERSON",
    "email": "CONTACT_EMAIL",
    "phone number": "CONTACT_PHONE",
    "address": "ADDRESS",
    "passport number": "GOVERNMENT_ID",
    "tax identification number": "GOVERNMENT_ID",
    "social security number": "GOVERNMENT_ID",
    "credit card number": "FINANCIAL_ID",
    "bank account number": "FINANCIAL_ID",
    "customer id": "CLIENT_ID",
    "organization": "PRIVATE_ORG",
    "ip address": "PRIVATE_LOCATION_OR_PATH",
    "password": "SECRET",
    "api key": "SECRET",
}

FIELD_LABELS = {
    "CONTACT_EMAIL": {"email", "e-mail", "email address", "почта", "электронная почта"},
    "CONTACT_PHONE": {"phone", "phone number", "номер телефона", "телефон"},
    "ADDRESS": {"address", "home address", "адрес"},
    "SECRET": {"api key", "api_key", "password", "token", "secret", "пароль", "токен"},
}


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    label: str
    score: float = 1.0
    source: str = "rule"


EMAIL = re.compile(r"(?<![\w.+-])[\w.!#$%&'*+/=?^`{|}~-]+@[\w-]+(?:\.[\w-]+)+")

PATTERNS = [
    ("CONTACT_EMAIL", EMAIL, 0),
    (
        "CONTACT_PHONE",
        r"(?<!\w)(?:\+\d[\d ()\u00a0.-]{7,19}\d|[78][ (.-]\d{3}[ )\d.-]{6,13}\d)(?!\w)",
        0,
    ),
    (
        "SECRET",
        r"(?i)\b(?:sk-(?:proj-|ant-)?[a-z0-9_-]{16,}|gh[pousr]_[a-z0-9]{20,}|github_pat_[a-z0-9_]{20,}|AKIA[A-Z0-9]{16})\b",
        0,
    ),
    (
        "SECRET",
        r"(?i)\b(?:api[_-]?key|secret|password|passwd|token|пароль)\b[\"']?\s*[:=]\s*[\"']?([^\s\"',;}]+)",
        1,
    ),
    (
        "SECRET",
        r"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----[\s\S]*?-----END (?:[A-Z ]+ )?PRIVATE KEY-----",
        0,
    ),
    ("SECRET", r"(?i)\bBearer\s+([A-Za-z0-9._~+/-]{8,}=*)", 1),
    (
        "GOVERNMENT_ID",
        r"(?i)\b(?:паспорт|passport|снилс|инн|ssn)\s*(?:номер|number|no\.?|№|[:=])?\s*([\d][\d -]{7,17}\d)",
        1,
    ),
    ("FINANCIAL_ID", r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]){11,30}\b", 0),
    (
        "PRIVATE_LOCATION_OR_PATH",
        r"(?:/Users/|/home/)[^\s/\"']+(?:/[^\s\"'<>]*)?|[A-Za-z]:\\Users\\[^\s\"'<>]+",
        0,
    ),
]
COMPILED = [(label, re.compile(pattern), group) for label, pattern, group in PATTERNS]


def luhn(value):
    digits = [int(x) for x in value if x.isdigit() and x.isascii()]
    if len(digits) not in range(13, 20) or len(set(digits)) < 2:
        return False
    return (
        sum(
            d if i % 2 == 0 else (d * 2 - 9 if d > 4 else d * 2) for i, d in enumerate(digits[::-1])
        )
        % 10
        == 0
    )


def merge_spans(spans, length):
    result = []
    for span in sorted(set(spans), key=lambda x: (x.start, -x.end, x.label)):
        require(0 <= span.start < span.end <= length, "invalid_detector_span", 503)
        if result and span.start < result[-1].end:
            old = result.pop()
            if "SECRET" in {old.label, span.label}:
                label = "SECRET"
            else:
                label = (
                    span.label if old.source == "model" and span.source != "model" else old.label
                )
            result.append(
                Span(
                    old.start,
                    max(old.end, span.end),
                    label,
                    max(old.score, span.score),
                    "model" if old.source == span.source == "model" else "merged",
                )
            )
        else:
            result.append(span)
    return result


FIELD_DELIMITER = re.compile(
    r"""(?:[\s'"`*,:;#=()\[\]{}]|\b(?:and|or|и|или|id|ssn|mrn|number|номер)\b)*""", re.I
)


def keep_model_boundaries(text, rules, predictions):
    by_label = {}
    for span in rules:
        if span.label in {"CLIENT_ID", "GOVERNMENT_ID", "FINANCIAL_ID", "CONTACT_PHONE"}:
            by_label.setdefault(span.label, []).append((span.start, span.end))
    for ranges in by_label.values():
        ranges.sort()
    for span in predictions:
        ranges = by_label.get(span.label, ())
        cursor = span.start
        index = bisect_left(ranges, (cursor,))
        while index < len(ranges):
            start, end = ranges[index]
            if (
                start >= span.end
                or end > span.end
                or not FIELD_DELIMITER.fullmatch(text[cursor:start])
            ):
                break
            cursor = max(cursor, end)
            index += 1
        if cursor == span.start or not FIELD_DELIMITER.fullmatch(text[cursor : span.end]):
            yield span


class RuleDetector:
    name = "rules"

    def predict(self, text, profile="contacts"):
        result = [Span(start, end, label) for start, end, label in structured_spans(text, profile)]
        for label, regex, group in COMPILED:
            if label == "PRIVATE_LOCATION_OR_PATH" and profile != "project":
                continue
            for match in regex.finditer(text):
                result.append(Span(*match.span(group), label))
        for match in re.finditer(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)", text):
            if luhn(match.group()):
                result.append(Span(*match.span(), "FINANCIAL_ID"))
        return result


class GLiNERDetector:
    name = "gliner"

    def __init__(self, path, threshold=0.5, device="cpu", threads=4):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        import torch
        from gliner import GLiNER

        torch.set_num_threads(threads)
        verify_model(path)
        self.model = (
            GLiNER.from_pretrained(path, local_files_only=True, strict=True).to(device).eval()
        )
        label_file = Path(path) / "label-map.json"
        self.labels = json.loads(label_file.read_text()) if label_file.exists() else LABELS
        self.stock_labels = not label_file.exists()
        self.english_labels = self.labels | ENGLISH_ID_LABELS if self.stock_labels else self.labels
        require(
            bool(self.labels) and set(self.labels.values()) <= set(LABELS.values()),
            "unsupported_model_labels",
            503,
        )
        self.threshold = threshold
        self.lock = threading.Lock()
        self.parameters = sum(p.numel() for p in self.model.parameters())

    def predict(self, text, profile="contacts"):
        import torch

        vocabulary = self.english_labels if english_context(text) else self.labels
        labels = [
            k
            for k, v in vocabulary.items()
            if profile == "project" or v not in {"PRIVATE_ORG", "PRIVATE_LOCATION_OR_PATH"}
        ]
        tokens = list(self.model.data_processor.words_splitter(text))
        if not tokens:
            return []
        result = []
        with self.lock, torch.inference_mode():
            for index in range(0, len(tokens), 144):
                group = tokens[index : index + 192]
                offset, end = group[0][1], group[-1][2]
                chunk = text[offset:end]
                if len(chunk) > 16_000:
                    raise GatewayError("unscannable_text", 422)
                entities = self.model.predict_entities(
                    chunk, labels, threshold=self.threshold, flat_ner=False
                )
                for entity in entities:
                    label = vocabulary[entity["label"]]
                    if chunk[
                        entity["start"] : entity["end"]
                    ].strip().casefold() in FIELD_LABELS.get(label, ()):
                        continue
                    start, stop = offset + entity["start"], offset + entity["end"]
                    if self.stock_labels:
                        bounds = model_bounds(
                            text,
                            start,
                            stop,
                            label,
                            entity["label"],
                            entity["score"],
                            self.threshold,
                        )
                        if bounds is None:
                            continue
                        start, stop = bounds
                    result.append(
                        Span(
                            start,
                            stop,
                            label,
                            float(entity["score"]),
                            "model",
                        )
                    )
        return result


class MMbertDetector:
    manifest_hash = "7dec3eaf578ce11c87b3bf72c7394546da7c12ef39f3f0eb901b61b1635441b1"

    def __init__(self, path, device="cpu"):
        from .research.encoder import label_maps

        root = Path(path)
        manifest = root / "checkpoint-manifest.json"
        if manifest.is_symlink() or not manifest.is_file() or manifest.stat().st_size > 8192:
            raise ValueError("Invalid mmBERT manifest")
        raw = manifest.read_bytes()
        if hashlib.sha256(raw).hexdigest() != self.manifest_hash:
            raise ValueError("Unexpected mmBERT checkpoint")
        files = json.loads(raw)["files"]
        allowed = set(files) | {manifest.name, ".DS_Store"}
        if any(item.name not in allowed or item.is_symlink() for item in root.iterdir()):
            raise ValueError("Unexpected mmBERT files")
        for name, digest in files.items():
            if name != "optimizer-state.pt":
                item = root / name
                if not item.is_file() or sha256(item) != digest:
                    raise ValueError("Invalid mmBERT artifact")

        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(
            root, local_files_only=True, trust_remote_code=False, use_fast=True
        )
        model, info = AutoModelForTokenClassification.from_pretrained(
            root,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            weights_only=True,
            attn_implementation="sdpa",
            reference_compile=False,
            torch_dtype=torch.float32,
            output_loading_info=True,
        )
        if (
            any(info.values())
            or not self.tokenizer.is_fast
            or model.config.id2label != label_maps()[0]
        ):
            raise ValueError("Incompatible mmBERT checkpoint")
        self.model = model.to(device).eval()
        self.parameters = sum(p.numel() for p in model.parameters())

    def predict(self, text, profile="contacts"):
        from .research.encoder import predict_document

        result = predict_document(self.model, self.tokenizer, text, device=self.device)
        return [
            Span(**span, source="model")
            for span in result["spans"]
            if profile == "project"
            or span["label"] not in {"PRIVATE_ORG", "PRIVATE_LOCATION_OR_PATH"}
        ]


class DetectionEngine:
    def __init__(self, model=None, private_literals=(), supplementary=None):
        self.rules = RuleDetector()
        self.model = model
        self.supplementary = supplementary
        self.private_literals = tuple(value for value in private_literals if value)
        self.definitions = OrderedDict()
        self.definition_lock = threading.Lock()

    def definition(self, text, profile):
        if not self.model:
            return self.detect(text, profile)
        key = (profile, hashlib.sha256(text.encode()).digest())
        with self.definition_lock:
            if key in self.definitions:
                self.definitions.move_to_end(key)
                return self.definitions[key]
        spans = tuple(self.detect(text, profile))
        with self.definition_lock:
            self.definitions[key] = spans
            if len(self.definitions) > 512:
                self.definitions.popitem(last=False)
        return spans

    def detect(self, text, profile="contacts"):
        require(profile in {"contacts", "project"}, "invalid_profile")
        spans = self.rules.predict(text, profile)
        if self.model:
            try:
                predictions = self.model.predict(text, profile)
                if getattr(self.model, "stock_labels", False):
                    predictions = list(keep_model_boundaries(text, spans, predictions))
                spans.extend(predictions)
                if self.supplementary is not None:
                    spans.extend(self.supplementary.predict(text, profile))
            except GatewayError:
                raise
            except Exception:
                raise GatewayError("detector_failed", 503) from None
        for value in self.private_literals:
            spans.extend(
                Span(m.start(), m.end(), "CLIENT_ID", source="dictionary")
                for m in re.finditer(re.escape(value), text)
            )
        return merge_spans(spans, len(text))
