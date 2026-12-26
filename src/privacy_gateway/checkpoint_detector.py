import hashlib
import json
import os
from itertools import chain
from pathlib import Path

from .detection import Span

LABELS = (
    "O",
    "SECRET",
    "CONTACT_EMAIL",
    "CONTACT_PHONE",
    "PERSON",
    "ADDRESS",
    "GOVERNMENT_ID",
    "FINANCIAL_ID",
    "CLIENT_ID",
    "PRIVATE_ORG",
    "PRIVATE_LOCATION_OR_PATH",
)
PROJECT_ONLY = {"PRIVATE_ORG", "PRIVATE_LOCATION_OR_PATH"}
CPU_PROBES = {
    "t01": "48483b2ab39991e80fea64abd75908d6347c453ef72c355619a03b3cc3f7801f",
    "r05": "bc5bf36c616d09794985c232aee3397ef8f7b772fae2447f87bdc74c562362b2",
    "s04": "4da00dbecccbab0f990438a46de7ef0d4db7a6484db028e04899c9fa02e3cfd3",
}
WINDOW = 510
OVERLAP = 128


def decode(tags, profile):
    result = []
    start = previous = 0
    for end, tag in enumerate(chain(tags, (0,))):
        kind = (tag + 1) // 2
        if kind != previous or tag % 2:
            if previous and (profile == "project" or LABELS[previous] not in PROJECT_ONLY):
                result.append(Span(start, end, LABELS[previous], source="model"))
            start = end
        previous = kind
    return result


def character_features(text):
    return [[n & 255, 256 + ((n >> 8) & 255), 512 + (n >> 16), 546, 563] for n in map(ord, text)]


def windows(ids, offsets, chars):
    if not ids or len(ids) != len(offsets):
        raise ValueError("Missing encoder tokens or offsets")
    frames = []
    width = min(len(ids), WINDOW) + 2
    owners = [None] * len(ids)
    for start in range(0, len(ids), WINDOW - OVERLAP):
        stop = min(start + WINDOW, len(ids))
        first = start + OVERLAP // 2 if start else 0
        for token in range(first, stop):
            owners[token] = len(frames) * width + token - start + 1
        frames.append([2, *ids[start:stop], 1])
        if stop == len(ids):
            break
    positions = [None] * len(chars)
    for owner, (left, right) in zip(owners, offsets, strict=True):
        if not 0 <= left <= right <= len(chars):
            raise ValueError("Invalid encoder offsets")
        for i in range(left, right):
            if positions[i] is None:
                positions[i] = owner
                chars[i][3:] = [530 + min(15, i - left), 547 + min(15, right - 1 - i)]
    fallback = next((p for p in reversed(positions) if p is not None), None)
    if fallback is None:
        raise ValueError("Unaligned encoder input")
    for i in reversed(range(len(chars))):
        if positions[i] is None:
            positions[i] = fallback
        else:
            fallback = positions[i]
    return frames, positions


def encoder_inputs(tokenizer, text, chars, device):
    import torch

    encoded = tokenizer(
        text, return_offsets_mapping=True, add_special_tokens=False, truncation=False, verbose=False
    )
    frames, positions = windows(encoded["input_ids"], encoded["offset_mapping"], chars)
    width = len(frames[0])
    ids = torch.tensor([f + [0] * (width - len(f)) for f in frames], device=device)
    lengths = torch.tensor([len(f) for f in frames], device=device)
    mask = torch.arange(width, device=device) < lengths[:, None]
    return ids, mask.long(), torch.tensor([positions], device=device)


def load_encoder(root):
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    from transformers.modeling_utils import no_init_weights

    options = dict(local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(root, **options, use_fast=True)
    config = AutoConfig.from_pretrained(root, **options, reference_compile=False)
    if (
        config.model_type != "modernbert"
        or not tokenizer.is_fast
        or (tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id) != (2, 1, 0)
    ):
        raise ValueError("Incompatible checkpoint encoder")
    with no_init_weights():
        encoder = AutoModel.from_config(config, trust_remote_code=False, attn_implementation="sdpa")
    return encoder, tokenizer


def build_tagger(encoder):
    import torch
    from torch import nn

    class Tagger(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = encoder
            self.char = nn.Embedding(564, 64)
            self.conv = nn.ModuleList(
                nn.Conv1d(64, 64, 5, padding=2 * d, dilation=d) for d in (1, 2, 4, 8, 16, 32)
            )
            self.norm = nn.ModuleList(nn.LayerNorm(64) for _ in self.conv)
            self.head = nn.Linear(64, 2 * len(LABELS) - 1)
            if encoder is not None:
                self.projection = nn.Linear(encoder.config.hidden_size, 64)

        def forward(self, chars, tokens):
            h = self.char(chars).mean(2)
            if self.encoder is not None:
                ids, mask, index = tokens
                projected = []
                for batch, attention in zip(ids.split(4), mask.split(4), strict=True):
                    states = self.encoder(
                        input_ids=batch, attention_mask=attention
                    ).last_hidden_state
                    projected.append(self.projection(states))
                h = h + torch.cat(projected).flatten(0, 1)[index]
            for layer, norm in zip(self.conv, self.norm, strict=True):
                h = norm(h + nn.functional.gelu(layer(h.transpose(1, 2)).transpose(1, 2)))
            return self.head(h).float()

    return Tagger()


class CheckpointDetector:
    def __init__(self, path, model_id, device="cpu", threads=4):
        if model_id not in CPU_PROBES:
            raise ValueError("Unknown checkpoint")
        os.environ.update(
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            TOKENIZERS_PARALLELISM="false",
        )
        import torch
        from safetensors.torch import load_file

        torch.set_num_threads(threads)
        root = Path(path)
        encoder, self.tokenizer = (None, None) if model_id == "t01" else load_encoder(root)
        self.name = model_id
        self.model = build_tagger(encoder)
        self.model.load_state_dict(
            load_file(root / "weights.safetensors", device="cpu"), strict=True, assign=True
        )
        self.model.eval()
        self.parameters = sum(p.numel() for p in self.model.parameters())
        probe = self.tags('Проверь e\u0301 and "example" 🧩')
        if hashlib.sha256(json.dumps([probe]).encode()).hexdigest() != CPU_PROBES[model_id]:
            raise ValueError("Checkpoint prediction mismatch")
        self.model.to(device)

    def tags(self, text):
        import torch

        if not text:
            return []
        device = self.model.char.weight.device
        chars = character_features(text)
        with torch.inference_mode():
            tokens = None
            if self.tokenizer is not None:
                tokens = encoder_inputs(self.tokenizer, text, chars, device)
            logits = self.model(torch.tensor([chars], device=device), tokens)
            if (
                logits.shape != (1, len(text), 2 * len(LABELS) - 1)
                or not torch.isfinite(logits).all()
            ):
                raise ValueError("Invalid checkpoint prediction")
            return logits[0].argmax(-1).tolist()

    def predict(self, text, profile="contacts"):
        return decode(self.tags(text), profile)
