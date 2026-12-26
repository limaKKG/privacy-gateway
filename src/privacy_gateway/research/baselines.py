import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import shutil
import sys
import time
import urllib.request
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

from ..assets import sha256
from .metrics import read_jsonl
from .sources import TRAIN_LABELS
from .training_runtime import gpu_job_lock

ROOT = Path(__file__).resolve().parents[3]
LOCK_PATH = ROOT / "baselines/model-lock.json"
LABEL_PATH = ROOT / "baselines/label-policy.json"
MODES = ("rules", "product", "product-raw", "opf", "gliner2")


def read_settings():
    lock = json.loads(LOCK_PATH.read_text())
    labels = json.loads(LABEL_PATH.read_text())
    if lock.get("schema_version") != 1 or labels.get("schema_version") != 1:
        raise ValueError("unsupported_baseline_lock_schema")
    for name in ("opf", "gliner2"):
        if not set(labels[name + "_map"].values()) <= set(TRAIN_LABELS):
            raise ValueError("unsupported_canonical_mapping")
    return lock, labels


def path_inside(root, relative):
    path = Path(relative)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError("unsafe_model_relative_path")
    return Path(root) / path


def expected_files(pin):
    files = dict(pin["files"])
    if pin.get("tokenizer_asset"):
        asset = pin["tokenizer_asset"]
        files[asset["file"]] = {"sha256": asset["sha256"]}
    return files


def verify_local_model(root, pin, *, require_manifest=True):
    root = Path(root).resolve()
    expected = expected_files(pin)
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if actual - set(expected) - {"manifest.json"}:
        raise ValueError("unexpected_model_files: " + repr(sorted(actual - set(expected))))
    for name, metadata in expected.items():
        path = path_inside(root, name)
        if not path.is_file() or sha256(path) != metadata["sha256"]:
            raise ValueError("model_file_hash_mismatch: " + name)
        if "size" in metadata and path.stat().st_size != metadata["size"]:
            raise ValueError("model_file_size_mismatch: " + name)
    manifest_path = root / "manifest.json"
    if require_manifest:
        manifest = json.loads(manifest_path.read_text())
        for key in ("repo_id", "revision"):
            if manifest.get(key) != pin[key]:
                raise ValueError("model_manifest_pin_mismatch: " + key)
        if manifest.get("files") != {key: value["sha256"] for key, value in expected.items()}:
            raise ValueError("model_manifest_files_mismatch")
    return {"path": str(root), "repo_id": pin["repo_id"], "revision": pin["revision"],
            "files": expected, "manifest_sha256": sha256(manifest_path)
            if manifest_path.is_file() else None}


def download_model(name, output, *, cache_dir=None, local_files_only=False):
    from huggingface_hub import snapshot_download

    lock, _ = read_settings()
    pin = lock["models"][name]
    output = Path(output).resolve()
    if output.exists():
        raise ValueError("model_destination_already_exists")
    snapshot = Path(snapshot_download(
        pin["repo_id"], revision=pin["revision"], allow_patterns=list(pin["files"]),
        cache_dir=cache_dir, local_files_only=local_files_only,
    ))
    for filename, metadata in pin["files"].items():
        if sha256(path_inside(snapshot, filename)) != metadata["sha256"]:
            raise ValueError("download_hash_mismatch: " + filename)
    output.mkdir(parents=True, exist_ok=False)
    for filename in pin["files"]:
        destination = path_inside(output, filename)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path_inside(snapshot, filename), destination)
    if pin.get("tokenizer_asset"):
        asset = pin["tokenizer_asset"]
        destination = path_inside(output, asset["file"])
        destination.parent.mkdir(parents=True, exist_ok=True)
        if local_files_only:
            cache = os.environ.get("TIKTOKEN_CACHE_DIR")
            if not cache:
                raise ValueError("local_OPF_download_requires_TIKTOKEN_CACHE_DIR")
            shutil.copyfile(Path(cache) / destination.name, destination)
        else:
            with urllib.request.urlopen(asset["url"], timeout=60) as source:
                with destination.open("xb") as target:
                    shutil.copyfileobj(source, target)
        if sha256(destination) != asset["sha256"]:
            raise ValueError("tokenizer_asset_hash_mismatch")
    manifest = {"schema_version": 1, "repo_id": pin["repo_id"], "revision": pin["revision"],
                "files": {key: value["sha256"] for key, value in expected_files(pin).items()},
                "model_lock_sha256": sha256(LOCK_PATH), "downloaded_unix": time.time(),
                "source": "pinned_huggingface_snapshot", "training_executed": False}
    write_json(output / "manifest.json", manifest)
    return verify_local_model(output, pin)


def package_receipt(pin):
    versions = {}
    for name, expected in pin["expected_versions"].items():
        version = importlib.metadata.version(name)
        versions[name] = version
        if version.split("+")[0] != expected:
            raise RuntimeError(f"runtime_version_mismatch: {name}={version}; expected {expected}")
    result = {"versions": versions, "python": sys.version, "platform": sys.platform}
    if pin.get("source_archive_url"):
        distribution = importlib.metadata.distribution("opf")
        data = distribution.read_text("direct_url.json")
        direct = json.loads(data) if data else {}
        archive = direct.get("archive_info", {})
        digest = archive.get("hashes", {}).get("sha256")
        if digest is None and archive.get("hash", "").startswith("sha256="):
            digest = archive["hash"].split("=", 1)[1]
        if direct.get("url") != pin["source_archive_url"] or (
            digest is not None and digest != pin["source_archive_sha256"]
        ):
            raise RuntimeError("opf_source_archive_provenance_mismatch")
        package = Path(distribution.locate_file("opf")).resolve()
        specification = importlib.util.find_spec("opf")
        if specification is None or Path(specification.origin).resolve() != package / "__init__.py":
            raise RuntimeError("opf_import_location_mismatch")
        actual = {"opf/" + path.relative_to(package).as_posix(): sha256(path)
                  for path in package.rglob("*.py")}
        if not actual or actual != pin.get("source_files_sha256"):
            raise RuntimeError("opf_installed_source_hash_mismatch")
        result["direct_url"] = direct
        result["source_files_sha256"] = actual
        result["archive_hash_in_install_metadata"] = digest is not None
    return result


def native_span(text, span, *, trim=False):
    if not isinstance(span, dict):
        raise ValueError("native_span_must_be_object")
    start, end, label = span.get("start"), span.get("end"), span.get("label")
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
        raise ValueError("invalid_native_unicode_offsets")
    if not isinstance(label, str) or not label:
        raise ValueError("invalid_native_label")
    if trim:
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
    if start == end or ("text" in span and span["text"] != text[start:end]):
        raise ValueError("native_surface_mismatch")
    if "confidence" in span:
        score = span["confidence"]
        if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("invalid_native_confidence")
    return {"start": start, "end": end, "label": label, "text": text[start:end]}


def deduplicate(spans):
    return [dict(start=start, end=end, label=label, text=surface)
            for start, end, label, surface in sorted({
                (s["start"], s["end"], s["label"], s["text"]) for s in spans})]


def mapped_result(text, spans, mapping, trace):
    native = deduplicate([native_span(text, span) for span in spans])
    canonical = sorted({(s["start"], s["end"], mapping[s["label"]])
                        for s in native if s["label"] in mapping})
    trace["unmapped_native_labels"] = dict(Counter(
        s["label"] for s in native if s["label"] not in mapping))
    return {"spans": [{"start": a, "end": b, "label": label} for a, b, label in canonical],
            "native_spans": native}


def validate_input(row, task_type):
    text = row.get("text")
    if not isinstance(text, str) or not isinstance(row.get("spans"), list):
        raise ValueError("input_requires_text_and_spans")
    if row.get("split", "dev") != "dev":
        raise ValueError("baseline_input_must_be_dev")
    if row.get("task_type", task_type) != task_type:
        raise ValueError("input_task_type_mismatch")
    for field in ("source", "language", "group_id"):
        if not isinstance(row.get(field), str) or not row[field]:
            raise ValueError("input_requires_nonempty_" + field)
    seen = set()
    for raw in row["spans"]:
        span = native_span(text, raw)
        key = (span["start"], span["end"], span["label"])
        if span["label"] not in TRAIN_LABELS or key in seen:
            raise ValueError("invalid_or_duplicate_gold_span")
        seen.add(key)
    if task_type == "candidate_policy":
        if row.get("task_type") != task_type or not isinstance(row.get("required_mask_spans"), list):
            raise ValueError("explicit_policy_gold_required")
        required = [native_span(text, span) for span in row["required_mask_spans"]]
        keys = {(s["start"], s["end"], s["label"]) for s in required}
        if keys != seen or len(keys) != len(required):
            raise ValueError("policy_mask_gold_mismatch")
    return text


def validate_result(text, result):
    if not isinstance(result, dict):
        raise ValueError("adapter_result_must_be_object")
    for field in ("spans", "native_spans"):
        if not isinstance(result.get(field), list):
            raise ValueError("adapter_result_requires_" + field)
        seen = set()
        for raw in result[field]:
            span = native_span(text, raw)
            key = (span["start"], span["end"], span["label"])
            if key in seen or (field == "spans" and span["label"] not in TRAIN_LABELS):
                raise ValueError("invalid_or_duplicate_prediction")
            seen.add(key)


def adaptive_gliner2_windows(model, text, labels, *, budget=512, overlap=32):
    if type(budget) is not int or budget <= 0 or type(overlap) is not int or overlap < 0:
        raise ValueError("invalid_chunk_budget")
    tokens = list(model.processor.word_splitter(text, lower=False))
    previous = 0
    for _, start, end in tokens:
        if type(start) is not int or type(end) is not int or not previous <= start < end <= len(text):
            raise ValueError("invalid_word_splitter_offsets")
        previous = end
    index = 0
    while index < len(tokens):
        start = 0 if index == 0 else tokens[index][1]
        low, high, best = index + 1, min(len(tokens), index + budget), None
        while low <= high:
            stop = (low + high) // 2
            end = len(text) if stop == len(tokens) else tokens[stop][1]
            schema = model.create_schema().entities(labels)
            encoded = model.processor.transform_record(text[start:end], schema, max_len=None)
            count = len(encoded.input_ids)
            if count <= budget:
                best = (stop, end, count)
                low = stop + 1
            else:
                high = stop - 1
        if best is None:
            raise ValueError("input_too_long: schema_or_single_word_exceeds_subtoken_budget")
        stop, end, count = best
        yield {"start": start, "end": end, "input_tokens": count,
               "word_start": index, "word_end": stop}
        if stop == len(tokens):
            break
        index = max(index + 1, stop - overlap)


class TorchAdapter:
    def __init__(self, device, threads):
        import torch

        self.torch = torch
        self.device = device
        torch.set_num_threads(threads)
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("cuda_unavailable")

    def synchronize(self):
        if self.device == "cuda":
            self.torch.cuda.synchronize()


class OPFAdapter(TorchAdapter):
    def __init__(self, path, pin, labels, device, threads):
        environment = package_receipt(pin)
        model_receipt = verify_local_model(path, pin)
        os.environ["TIKTOKEN_CACHE_DIR"] = str(Path(path).resolve() / "tiktoken-cache")
        flags = {"OPF_TORCH_COMPILE": "0", "OPF_ATTN_LOW_PRECISION": "0",
                 "OPF_ALLOW_TF32": "0", "OPF_EXPERTS_PER_TOKEN": "4",
                 "OPF_MOE_TRITON": "1" if device == "cuda" else "0"}
        os.environ.update(flags)
        super().__init__(device, threads)
        from opf import OPF

        directory = Path(path).resolve() / "original"
        self.model = OPF(model=str(directory), device=device, decode_mode="viterbi",
                         context_window_length=4096, trim_whitespace=True,
                         output_mode="typed", output_text_only=False,
                         discard_overlapping_predicted_spans=False)
        self.model.set_viterbi_decoder(calibration_path=directory / "viterbi_calibration.json")
        runtime, decoder = self.model.get_prediction_components()
        if runtime.n_ctx != 4096 or decoder is None:
            raise RuntimeError("opf_runtime_decoder_contract_mismatch")
        self.mapping = labels["opf_map"]
        self.metadata = {"model": model_receipt, "environment": environment,
                         "decoder": "official_constrained_BIOES_Viterbi",
                         "context_window_length": runtime.n_ctx, "runtime_flags": flags}

    def predict(self, text, trace):
        raw = self.model.redact(text).to_dict()
        trace["output"] = raw
        if raw.get("text") != text or raw.get("summary", {}).get("decoded_mismatch") is not False:
            raise ValueError("opf_decoded_text_mismatch")
        spans = raw.get("detected_spans")
        if not isinstance(spans, list):
            raise ValueError("opf_missing_detected_spans")
        return mapped_result(text, spans, self.mapping, trace)


class GLiNER2Adapter(TorchAdapter):
    def __init__(self, path, pin, labels, device, threads):
        environment = package_receipt(pin)
        model_receipt = verify_local_model(path, pin)
        super().__init__(device, threads)
        from gliner2 import GLiNER2

        self.model = GLiNER2.from_pretrained(
            str(Path(path).resolve()), map_location=device, quantize=False, compile=False,
            attention_backend="standard", local_files_only=True,
        ).eval()
        if self.model.config.max_width != 8:
            raise ValueError("gliner2_max_span_width_mismatch")
        self.labels = labels["gliner2_native_labels"]
        self.mapping = labels["gliner2_map"]
        self.metadata = {"model": model_receipt, "environment": environment,
                         "max_span_width_words": 8, "input_subtoken_budget": 512,
                         "requested_word_overlap": 32, "attention_backend": "standard"}

    def predict(self, text, trace):
        spans = []
        trace["chunks"] = []
        with self.torch.inference_mode():
            for window in adaptive_gliner2_windows(self.model, text, self.labels):
                start, end = window["start"], window["end"]
                chunk = text[start:end]
                current = dict(window)
                trace["chunks"].append(current)
                raw = self.model.extract_entities(
                    chunk, self.labels, threshold=0.5, include_confidence=True,
                    include_spans=True, max_len=None, overlap_policy="disallow",
                )
                current["output"] = raw
                if not isinstance(raw, dict) or not isinstance(raw.get("entities"), dict):
                    raise ValueError("gliner2_missing_entities")
                current["normalized_offsets"] = []
                for label, entities in raw["entities"].items():
                    if not isinstance(entities, list):
                        raise ValueError("gliner2_entities_must_be_list")
                    for entity in entities:
                        if not isinstance(entity, dict) or "text" not in entity:
                            raise ValueError("gliner2_entity_requires_surface")
                        normalized = native_span(chunk, dict(entity, label=label), trim=True)
                        if (normalized["start"], normalized["end"]) != (
                            entity.get("start"), entity.get("end")
                        ):
                            current["normalized_offsets"].append({
                                "raw": [entity.get("start"), entity.get("end")],
                                "normalized": [normalized["start"], normalized["end"]],
                                "label": label,
                            })
                        normalized["start"] += start
                        normalized["end"] += start
                        spans.append(normalized)
        return mapped_result(text, spans, self.mapping, trace)


class ProductAdapter:
    def __init__(self, name, path, pin, device, threads):
        from ..detection import DetectionEngine, GLiNERDetector
        from ..personal import PersonalPolicy

        self.name = name
        self.device = device
        self.detector = None
        self.metadata = {"profile": "project", "personal_policy": PersonalPolicy().values()}
        if name != "rules":
            self.metadata["environment"] = package_receipt(pin)
            self.metadata["model"] = verify_local_model(path, pin)
            self.detector = GLiNERDetector(str(path), threshold=0.5, device=device, threads=threads)
        self.engine = DetectionEngine(self.detector)
        self.policy = PersonalPolicy()

    def synchronize(self):
        if self.device == "cuda" and self.detector is not None:
            import torch

            torch.cuda.synchronize()

    def predict(self, text, trace):
        from ..detection import merge_spans

        if self.name == "product-raw":
            return self.predict_raw(text, trace)
        spans = merge_spans(list(self.engine.detect(text, "project")) + self.policy.spans(text),
                            len(text))
        trace["output"] = [asdict(span) for span in spans]
        return mapped_result(text, trace["output"], {label: label for label in TRAIN_LABELS}, trace)

    def predict_raw(self, text, trace):
        import torch

        model = self.detector.model
        processor = model.data_processor
        words = [token for token, _, _ in processor.words_splitter(text)]
        if not words:
            trace["output"] = []
            return {"spans": [], "native_spans": []}
        if len(words) > model.config.max_len:
            raise ValueError("raw_gliner_word_limit_no_truncation")
        inputs, _ = processor.prepare_inputs([words], [list(TRAIN_LABELS.values())])
        if processor.preprocess_text:
            inputs = processor.prepare_texts(inputs)
        encoded = processor.transformer_tokenizer(inputs, is_split_into_words=True, truncation=False)
        count = len(encoded["input_ids"][0])
        limit = processor.transformer_tokenizer.model_max_length
        if limit < 1_000_000 and count > limit:
            raise ValueError("raw_gliner_subtoken_limit_no_truncation")
        trace["input_tokens"] = count
        with torch.inference_mode():
            raw = model.predict_entities(text, list(TRAIN_LABELS.values()), flat_ner=True,
                                         multi_label=False, threshold=0.5)
        trace["output"] = raw
        return mapped_result(text, raw, {value: key for key, value in TRAIN_LABELS.items()}, trace)


def create_adapter(name, path=None, *, device="cpu", threads=2):
    if name not in MODES or device not in ("cpu", "cuda") or not 1 <= threads <= 16:
        raise ValueError("invalid_adapter_options")
    if name != "rules" and not path:
        raise ValueError("model_path_required")
    if name == "rules" and device != "cpu":
        raise ValueError("rules_baseline_is_CPU_only")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    lock, labels = read_settings()
    if name == "opf":
        return OPFAdapter(path, lock["models"][name], labels, device, threads)
    if name == "gliner2":
        return GLiNER2Adapter(path, lock["models"][name], labels, device, threads)
    return ProductAdapter(name, path, lock["models"]["product"], device, threads)


def safe_raw(value):
    if isinstance(value, dict):
        return {str(k): safe_raw(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe_raw(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return {"nonfinite_number": repr(value)}
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    return {"python_type": type(value).__name__, "representation": repr(value)}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_line(destination, value):
    destination.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
    destination.flush()


def error_text(stage, exc):
    return f"{stage}: {type(exc).__name__}: {exc}"


def run_predictions(rows, factory, output, receipt, *, warmup=2):
    identifiers = [row.get("id") for row in rows]
    if (not rows or any(not isinstance(value, str) or not value for value in identifiers)
            or len(set(identifiers)) != len(identifiers)):
        raise ValueError("input_requires_unique_nonempty_ids")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    with (output / "gold.jsonl").open("x", encoding="utf-8") as destination:
        for row in rows:
            write_line(destination, row)
    receipt.update(status="running", started_unix=time.time(), rows=len(rows), uses_gold=False,
                   gold_sha256=sha256(output / "gold.jsonl"), model_training_executed=False)
    write_json(output / "receipt.json", receipt)
    adapter, load_error, fatal_error = None, None, None
    begin = time.perf_counter()
    try:
        adapter = factory()
        adapter.synchronize()
        receipt["adapter"] = adapter.metadata
    except BaseException as exc:
        load_error = error_text("initialization_failure", exc)
    receipt["load_seconds"] = time.perf_counter() - begin
    receipt["initialization_error"] = load_error
    warmups = []
    if adapter is not None and load_error is None:
        for row in rows[:warmup]:
            trace, error = {}, None
            begin = time.perf_counter()
            try:
                text = validate_input(row, receipt["task_type"])
                adapter.synchronize()
                begin = time.perf_counter()
                result = adapter.predict(text, trace)
                adapter.synchronize()
                validate_result(text, result)
            except BaseException as exc:
                error = error_text("warmup_failure", exc)
                if not isinstance(exc, Exception):
                    fatal_error = error
            warmups.append({"id": row["id"], "latency_ms": (time.perf_counter() - begin) * 1000,
                            "parse_error": error, "raw": safe_raw(trace)})
            if fatal_error:
                break
    write_json(output / "warmup.json", warmups)
    failures = 0
    with (output / "predictions.jsonl").open("x", encoding="utf-8") as predictions:
        with (output / "native.jsonl").open("x", encoding="utf-8") as native:
            for row in rows:
                trace, error, executed = {}, load_error or fatal_error, False
                result = {"spans": [], "native_spans": []}
                elapsed = 0.0
                if error is None:
                    begin = time.perf_counter()
                    try:
                        text = validate_input(row, receipt["task_type"])
                        adapter.synchronize()
                        begin = time.perf_counter()
                        executed = True
                        result = adapter.predict(text, trace)
                        adapter.synchronize()
                        validate_result(text, result)
                    except BaseException as exc:
                        error = error_text("prediction_failure", exc)
                        result = {"spans": [], "native_spans": []}
                        if not isinstance(exc, Exception):
                            fatal_error = error
                        try:
                            adapter.synchronize()
                        except Exception as sync_exc:
                            trace["synchronization_error"] = error_text("cuda_sync", sync_exc)
                    elapsed = (time.perf_counter() - begin) * 1000
                prediction = {"id": row["id"], **result, "parse_error": error,
                              "latency_ms": elapsed, "inference_executed": executed}
                write_line(predictions, prediction)
                write_line(native, {"id": row["id"], "parse_error": error,
                                    "raw": safe_raw(trace)})
                failures += int(error is not None)
    receipt.update(status="failed" if load_error or fatal_error else "complete",
                   finished_unix=time.time(), parse_failures=failures,
                   fatal_error=fatal_error, warmup_rows=len(warmups),
                   predictions_sha256=sha256(output / "predictions.jsonl"),
                   native_sha256=sha256(output / "native.jsonl"),
                   warmup_sha256=sha256(output / "warmup.json"),
                   latency_scope="per-row tokenize/forward/decode/validation; excludes load/warmup; "
                   "initialization failures have zero latency and inference_executed=false")
    write_json(output / "receipt.json", receipt)
    return receipt


def source_receipt():
    names = ("src/privacy_gateway/research/baselines.py", "src/privacy_gateway/research/sources.py",
             "src/privacy_gateway/research/training_runtime.py", "scripts/predict_baseline.py",
             "src/privacy_gateway/detection.py", "src/privacy_gateway/recognizers.py",
             "src/privacy_gateway/personal.py", "src/privacy_gateway/assets.py",
             "baselines/model-lock.json", "baselines/label-policy.json", "pyproject.toml", "uv.lock")
    return {name: sha256(ROOT / name) for name in names}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Pinned offline privacy baseline adapters")
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("download")
    download.add_argument("--adapter", choices=("opf", "gliner2"), required=True)
    download.add_argument("--output", type=Path, required=True)
    download.add_argument("--cache-dir", type=Path)
    download.add_argument("--local-files-only", action="store_true")
    verify = commands.add_parser("verify")
    verify.add_argument("--adapter", choices=("opf", "gliner2", "product"), required=True)
    verify.add_argument("--model", type=Path, required=True)
    predict = commands.add_parser("predict")
    predict.add_argument("--adapter", choices=MODES, required=True)
    predict.add_argument("--model", type=Path)
    predict.add_argument("--gold", type=Path, required=True)
    predict.add_argument("--gold-sha256", required=True)
    predict.add_argument("--output", type=Path, required=True)
    predict.add_argument("--task-type", choices=("span_extraction", "candidate_policy"), required=True)
    predict.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    predict.add_argument("--threads", type=int, default=2)
    predict.add_argument("--warmup", type=int, default=2)
    args = parser.parse_args(argv)
    try:
        if args.command == "download":
            result = download_model(args.adapter, args.output, cache_dir=args.cache_dir,
                                    local_files_only=args.local_files_only)
        elif args.command == "verify":
            lock, _ = read_settings()
            result = verify_local_model(args.model, lock["models"][args.adapter])
        else:
            if not 1 <= args.threads <= 16 or not 0 <= args.warmup <= 20:
                raise ValueError("invalid_threads_or_warmup")
            if sha256(args.gold) != args.gold_sha256:
                raise ValueError("input_sha256_mismatch")
            lock, _ = read_settings()
            sources = source_receipt()
            revision = (hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
                        if args.adapter == "rules" else lock["models"][
                            "product" if args.adapter.startswith("product") else args.adapter
                        ]["revision"])
            settings = {"device": args.device, "threads": args.threads, "warmup": args.warmup,
                        "threshold": None if args.adapter in ("rules", "opf") else 0.5,
                        "input_order": "unchanged", "split": "dev", "tuning_performed": False,
                        "profile": "project" if args.adapter in ("rules", "product") else None,
                        "label_policy_sha256": sha256(LABEL_PATH),
                        "model_lock_sha256": sha256(LOCK_PATH),
                        "shared_gpu_job_lock": args.device == "cuda" and args.adapter != "rules"}
            receipt = {"schema_version": 1, "name": args.adapter, "mode": args.adapter,
                       "model_revision": revision, "settings": settings, "source_files": sources,
                       "task_type": args.task_type, "input_sha256": args.gold_sha256,
                       "input_path": str(args.gold.resolve()), "uses_gold": False,
                       "cuda_synchronized": args.device == "cuda" and args.adapter != "rules",
                       "policy_comparison_caveat": "OPF private-only masking differs from "
                       "extraction PERSON gold that includes public names; task gold stays distinct"}
            with ExitStack() as stack:
                def factory():
                    if settings["shared_gpu_job_lock"]:
                        stack.enter_context(gpu_job_lock())
                    return create_adapter(args.adapter, args.model,
                                          device=args.device, threads=args.threads)

                result = run_predictions(read_jsonl(args.gold), factory,
                                         args.output, receipt, warmup=args.warmup)
    except (ValueError, OSError, importlib.metadata.PackageNotFoundError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return int(result.get("status") == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
