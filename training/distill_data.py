import gzip
import hashlib
import json
import os
import time
import unicodedata
from pathlib import Path

import numpy as np

RUN_ROOT = Path(os.environ.get("DISTILL_ROOT", "runs"))
OUT = RUN_ROOT / "distill"
BASE = Path("runs/codex-study")
POLICY = Path("data/research-v2/policy")
V1 = Path("data/research-v1")
TEACHER = Path(os.environ.get("DISTILL_TEACHER", BASE / "jobs/edges-42"))


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_text())


def write(p, data):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(p)


def rows(p):
    with (gzip.open if p.suffix == ".gz" else open)(p, "rt") as f:
        yield from map(json.loads, f)


def norm(t):
    return " ".join(unicodedata.normalize("NFKC", t).casefold().split())


def key(r):
    return hashlib.sha256(r["id"].encode()).hexdigest()


def checked(root, name, split):
    p = root / name
    expected = (
        read(BASE / "data/manifest.json")["sha256"][p.name]
        if root == BASE
        else read(root / "manifest.json")["files"][name]["sha256"]
    )
    if sha(p) != expected:
        raise ValueError(p)
    for r in rows(p):
        if r["split"] != split or not r["text"]:
            raise ValueError(r["id"])
        for s in r["spans"]:
            a, b = s["start"], s["end"]
            if (
                not (0 <= a < b <= len(r["text"]))
                or s.get("text", r["text"][a:b]) != r["text"][a:b]
            ):
                raise ValueError(r["id"])
        yield r


def train():
    data = list(checked(BASE, "data/train.jsonl", "train"))
    seen = {norm(r["text"]) for r in data}
    new = 0
    for r in sorted(checked(POLICY, "canonical/train.jsonl.gz", "train"), key=key):
        if len(r["text"]) <= 480 and norm(r["text"]) not in seen:
            data.append(r)
            seen.add(norm(r["text"]))
            new += 1
            if new == 2400:
                break
    return data


def order(data):
    return hashlib.sha256(json.dumps([r["id"] for r in data]).encode()).hexdigest()


THIRD = RUN_ROOT / "distill3"
SECOND = RUN_ROOT / "distill2"
EXTRACTION = Path("data/research-v2/extraction")


def mixture():
    data = train()[:4080]
    seen = {norm(r["text"]) for r in data}
    for r in sorted(checked(EXTRACTION, "canonical/train.jsonl.gz", "train"), key=key):
        if r["source"] != "gretelai/gretel-pii-masking-en-v1" or r["source_split"] != "train":
            continue
        if len(r["text"]) <= 480 and norm(r["text"]) not in seen:
            data.append(r)
            seen.add(norm(r["text"]))
            if len(data) == 5280:
                return data
    raise ValueError("insufficient Gretel rows")


def cache(second=False):
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    from training.code_mask import forward, pack, prepare

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    receipt = read(TEACHER / "receipt.json")
    checkpoint = TEACHER / "checkpoint" if (TEACHER / "checkpoint").is_dir() else TEACHER
    for f, h in receipt["files"].items():
        if sha(checkpoint / f) != h:
            raise ValueError(f)
    if sha(BASE / "data/train.jsonl") != receipt["data"]["train.jsonl"]:
        raise ValueError("teacher training mismatch")
    dest = SECOND if second else OUT
    data = mixture() if second else train()
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    features = prepare(tok, [dict(id=r["id"], text=r["text"]) for r in data], False)
    model = AutoModelForTokenClassification.from_pretrained(
        checkpoint,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        reference_compile=False,
        attn_implementation="sdpa",
        torch_dtype=torch.float32,
    ).eval()
    indices = sorted(range(4080 if second else 0, len(data)), key=lambda i: len(features[i][0]))
    logits = np.zeros((len(data), max(len(r["text"]) for r in data)), dtype=np.float32)
    if second:
        previous = read(OUT / "cache.json")
        original = train()
        if (
            previous["order"] != order(original)
            or previous["teacher"] != receipt["files"]["model.safetensors"]
            or sha(OUT / "teacher.npy") != previous["sha256"]
            or original[:4080] != data[:4080]
        ):
            raise ValueError("cache prefix mismatch")
        logits[:4080] = np.load(OUT / "teacher.npy")[:4080]
    start = time.monotonic()
    with torch.inference_mode():
        for j in range(0, len(indices), 16):
            ids = indices[j : j + 16]
            z = forward(model, pack(features, ids, tok.pad_token_id, "cpu"), "edges")
            for i, t in zip(ids, z.numpy(), strict=True):
                n = len(data[i]["text"])
                logits[i, :n] = t[:n]
            if j % 320 == 0:
                print(j, len(data), time.monotonic() - start, flush=True)
    if not np.isfinite(logits).all():
        raise ValueError("nonfinite teacher logits")
    np.save(dest / "teacher.npy", logits)
    write(
        dest / "cache.json",
        dict(
            rows=len(data),
            order=order(data),
            teacher=receipt["files"]["model.safetensors"],
            seconds=time.monotonic() - start,
            sha256=sha(dest / "teacher.npy"),
        ),
    )


if __name__ == "__main__":
    import sys

    if sys.argv[1:] not in ([], ["d1"], ["d2"]):
        raise ValueError("use d1 or d2")
    second = sys.argv[1:] == ["d2"]
    dest = SECOND if second else OUT
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "cache.json").exists():
        raise FileExistsError("choose a fresh DISTILL_ROOT")
    cache(second)
