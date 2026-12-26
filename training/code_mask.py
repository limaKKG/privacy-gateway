import argparse
import gc
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForTokenClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from privacy_gateway.research.metrics import file_sha256, read_jsonl
from privacy_gateway.research.training_runtime import optimizer_groups

WIDTH = 16
HEAD = 1 + 2 * WIDTH
BATCH = 32
EPOCHS = 2
CFG = dict(schema_version=2, method="mmbert", encoder_learning_rate=3e-5, head_learning_rate=5e-4)
MODES = ("token", "edges", "worst", "both")


def save(path, d):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def prepare(tokenizer, rows, train):
    data = []
    for row in rows:
        text = row["text"]
        toks = tokenizer(text, return_offsets_mapping=True, truncation=False)
        if len(toks["input_ids"]) > 512 or not text:
            raise ValueError(f"input outside study limits {row['id']}")
        coords = [None] * len(text)
        for t, (a, b) in enumerate(toks["offset_mapping"]):
            if not 0 <= a <= b <= len(text):
                raise ValueError("invalid input offset")
            for j in range(a, b):
                if coords[j] is None:
                    coords[j] = (
                        t,
                        min(j - a, WIDTH - 2) + 1,
                        min(b - j - 1, WIDTH - 2) + 1 + WIDTH,
                    )
        next_token = None
        last = next((x[0] for x in reversed(coords) if x), None)
        if last is None:
            raise ValueError("empty tokenization")
        for j in reversed(range(len(text))):
            if coords[j]:
                next_token = coords[j][0]
            else:
                coords[j] = (next_token if next_token is not None else last, WIDTH, 2 * WIDTH)
        y = [0.0] * len(text)
        if train:
            for span in row["spans"]:
                i, j = span["start"], span["end"]
                if not 0 <= i < j <= len(text):
                    raise ValueError("invalid training span")
                y[i:j] = [1.0] * (j - i)
        data.append((toks["input_ids"], coords, y))
    return data


def pack(data, indices, pad, device):
    rows = [data[i] for i in indices]
    length = 8 * math.ceil(max(len(t[0]) for t in rows) / 8)
    width = max(len(t[1]) for t in rows)
    ids = torch.tensor([x + [pad] * (length - len(x)) for x, _, _ in rows], device=device)
    mask = torch.tensor([[1] * len(x) + [0] * (length - len(x)) for x, _, _ in rows], device=device)
    coord = torch.tensor([x + [(0, 1, 1)] * (width - len(x)) for _, x, _ in rows], device=device)
    gold = torch.tensor([x + [-1.0] * (width - len(x)) for _, _, x in rows], device=device)
    t, left, right = coord.unbind(-1)
    return (
        ids,
        mask,
        torch.stack((t * HEAD, t * HEAD + left, t * HEAD + right), dim=-1).flatten(1),
        gold,
    )


def forward(model, batch, mode):
    ids, mask, index, y = batch
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ids.is_cuda):
        logits = model(input_ids=ids, attention_mask=mask).logits
    z = logits.flatten(1).gather(1, index).view(*y.shape, 3).float()
    if mode in ("edges", "both"):
        return z[:, :, 0] + z[:, :, 1] + z[:, :, 2]
    return z[:, :, 0]


def loss(scores, y, mode):
    valid = y >= 0
    positive = y == 1
    signed = torch.where(positive, -scores, scores)
    err = F.softplus(signed)
    weights = valid.float() * (1 + 2 * positive.float())
    per_doc = (err * weights).sum(1) / weights.sum(1).clamp_min(1)
    if mode in ("worst", "both"):
        for chosen, factor in ((positive, 0.2), (valid & ~positive, 0.1)):
            n = chosen.sum(1)
            smooth = (
                torch.logsumexp((err * 4).masked_fill(~chosen, -1e4), 1)
                - n.clamp_min(1).float().log()
            ) / 4
            per_doc = per_doc + factor * torch.where(n > 0, smooth, 0.0)
    return per_doc.mean()


def plan(data, epoch):
    rng = random.Random(42 + epoch)
    order = list(range(len(data)))
    rng.shuffle(order)
    batches = []
    for j in range(0, len(order), 512):
        local = sorted(order[j : j + 512], key=lambda i: len(data[i][0]))
        batches.extend(local[k : k + BATCH] for k in range(0, len(local), BATCH))
    rng.shuffle(batches)
    return batches


def load(path, seed, init):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = AutoModelForTokenClassification.from_pretrained(
        path,
        local_files_only=True,
        trust_remote_code=False,
        weights_only=True,
        num_labels=HEAD,
        torch_dtype=torch.float32,
        attn_implementation="sdpa",
        reference_compile=False,
    )
    if init:
        with torch.no_grad():
            model.classifier.weight[1:].zero_()
            if model.classifier.bias is not None:
                model.classifier.bias[1:].zero_()
    return model.cuda()


def step(model, batch, mode, micro):
    total = batch[0].size(0)
    losses = []
    for i in range(0, total, micro):
        sub = tuple(x[i : i + micro] for x in batch)
        value = loss(forward(model, sub, mode), sub[-1], mode) * (sub[0].size(0) / total)
        value.backward()
        losses.append(value.detach())
    return torch.stack(losses).sum()


def benchmark(model, batches):
    out = []
    model.train()
    total = torch.cuda.get_device_properties(0).total_memory
    probes = sorted(batches, key=lambda b: b[0].shape[1])[-6:]
    for micro in [8, 16, 32]:
        torch.cuda.reset_peak_memory_stats()
        try:
            for cycle in range(2):
                torch.cuda.synchronize()
                start = time.perf_counter()
                for batch in probes:
                    model.zero_grad(set_to_none=True)
                    v = step(model, batch, "both", micro)
                torch.cuda.synchronize()
                seconds = time.perf_counter() - start
            peak = torch.cuda.max_memory_allocated()
            result = dict(
                micro=micro,
                wall=seconds,
                examples_s=sum(b[0].shape[0] for b in probes) / seconds,
                peak_bytes=peak,
                usable=peak < 0.72 * total and bool(torch.isfinite(v)),
            )
        except torch.cuda.OutOfMemoryError:
            result = dict(micro=micro, usable=False, error="oom")
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        out.append(result)
        print(json.dumps(result), flush=True)
    choice = max((x for x in out if x["usable"]), key=lambda x: x["examples_s"])
    return dict(
        micro=choice["micro"], probes=out, device=torch.cuda.get_device_name(), train_only=True
    )


def train(model, train_batches, micro, mode, out):
    groups = optimizer_groups(model, CFG)
    optim = torch.optim.AdamW(groups, weight_decay=0.01, fused=True)
    steps = len(train_batches)
    warm = max(1, int(steps * 0.06))
    sched = torch.optim.lr_scheduler.LambdaLR(
        optim, lambda k: min((k + 1) / warm, (steps - k) / max(1, steps - warm))
    )
    model.train()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    losses = []
    for k, batch in enumerate(train_batches, 1):
        optim.zero_grad(set_to_none=True)
        v = step(model, batch, mode, micro)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
        optim.step()
        sched.step()
        losses.append(v)
        if k % 10 == 0 or k == steps:
            values = torch.stack(losses).tolist()
            if not all(math.isfinite(x) for x in values):
                raise ValueError("nonfinite training")
            losses = []
            entry = dict(
                step=k, mean_loss=sum(values) / len(values), elapsed=time.perf_counter() - start
            )
            with (out / "metrics.jsonl").open("a") as f:
                print(json.dumps(entry), file=f)
            print(json.dumps(entry), flush=True)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    return dict(
        steps=steps,
        train_seconds=seconds,
        examples_per_second=sum(x[0].shape[0] for x in train_batches) / seconds,
        peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
    )


def spans(mask):
    result = []
    a = None
    for i, on in enumerate(mask + [False]):
        if on and a is None:
            a = i
        if not on and a is not None:
            result.append(dict(start=a, end=i, label="MASK"))
            a = None
    return result


@torch.inference_mode()
def predict(model, rows, data, tokenizer, mode, out, micro):
    model.eval()
    indices = sorted(range(len(rows)), key=lambda i: len(data[i][0]))
    pred = [None] * len(rows)
    start = time.perf_counter()
    for k in range(0, len(rows), micro):
        part = indices[k : k + micro]
        b = pack(data, part, tokenizer.pad_token_id, "cuda")
        scores = forward(model, b, mode)
        if not torch.isfinite(scores).all():
            raise ValueError("nonfinite predictions")
        for i, mask in zip(part, (scores >= 0).tolist(), strict=True):
            pred[i] = dict(
                id=rows[i]["id"], spans=[], native_spans=spans(mask[: len(rows[i]["text"])])
            )
    seconds = time.perf_counter() - start
    path = out / "predictions.jsonl"
    with path.open("x") as f:
        for record in pred:
            print(json.dumps(record), file=f)
    return dict(
        inference_seconds=seconds, dev_documents=len(rows), predictions_sha256=file_sha256(path)
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=(*MODES, "profile"), required=True)
    parser.add_argument("--seed", type=int, choices=[42, 43, 44], required=True)
    parser.add_argument("--profile", type=Path)
    opt = parser.parse_args()
    out = opt.output
    out.mkdir(parents=True, exist_ok=False)
    source = json.loads((opt.data / "manifest.json").read_text())
    for name in ("train.jsonl", "dev.jsonl"):
        if source["sha256"][name] != file_sha256(opt.data / name):
            raise ValueError("data mismatch")
    rows = read_jsonl(opt.data / "train.jsonl")
    if len(rows) != 2880 or not all(r["split"] == "train" for r in rows):
        raise ValueError("training split")
    model_info = json.loads(Path("jobs/wide-mmbert/model-inputs.json").read_text())
    repo = (
        Path(os.environ["HF_HOME"])
        / "hub"
        / ("models--" + model_info["repo_id"].replace("/", "--"))
        / "snapshots"
        / model_info["revision"]
    )
    if not all(file_sha256(repo / k) == h for k, h in model_info["files"].items()):
        raise ValueError("model digest")
    tokenizer = AutoTokenizer.from_pretrained(
        repo, local_files_only=True, use_fast=True, trust_remote_code=False
    )
    data = prepare(tokenizer, rows, True)
    schedule = [idx for epoch in range(EPOCHS) for idx in plan(data, epoch)]
    order = [rows[i]["id"] for idx in schedule for i in idx]
    if len(set(order)) != len(rows) or len(order) != len(rows) * EPOCHS:
        raise ValueError("exposure mismatch")
    model = load(repo, opt.seed, True)
    batches = [pack(data, idx, tokenizer.pad_token_id, "cuda") for idx in schedule]
    base = dict(
        status="running",
        mode=opt.mode,
        seed=opt.seed,
        optimizer=CFG,
        train_rows=len(rows),
        input_tokens=sum(len(t[0]) for t in data) * EPOCHS,
        unique_documents=len(set(order)),
        seen_order_sha256=hashlib.sha256(json.dumps(order).encode()).hexdigest(),
        epochs=EPOCHS,
        effective_batch=BATCH,
        source=file_sha256(Path(__file__)),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        model=model_info,
        data=source["sha256"],
        started=time.time(),
        gpu=torch.cuda.get_device_name(),
    )
    save(out / "receipt.json", base)
    if opt.mode == "profile":
        save(out / "profile.json", benchmark(model, batches[: len(batches) // 2]))
        save(out / "receipt.json", dict(base, status="profiled", optimizer_steps=0))
        return
    micro = json.loads(opt.profile.read_text())["micro"]
    if micro not in (8, 16, 32):
        raise ValueError("invalid profile")
    base.update(microbatch=micro, profile_sha256=file_sha256(opt.profile))
    base.update(train(model, batches, micro, opt.mode, out))
    model.eval()
    sample = tuple(x[:micro] for x in batches[0])
    with torch.no_grad():
        expected = forward(model, sample, opt.mode)
    ck = out / "checkpoint"
    model.save_pretrained(ck, safe_serialization=True)
    tokenizer.save_pretrained(ck)
    save(ck / "mask.json", dict(mode=opt.mode, width=WIDTH, threshold=0))
    base["files"] = {p.name: file_sha256(p) for p in ck.iterdir() if p.is_file()}
    del model, batches
    gc.collect()
    torch.cuda.empty_cache()
    model = load(ck, opt.seed, False).eval()
    with torch.no_grad():
        actual = forward(model, sample, opt.mode)
    delta = float((actual - expected).abs().max())
    if not math.isfinite(delta) or delta > 0.02 or not torch.equal(actual >= 0, expected >= 0):
        raise ValueError("checkpoint reload mismatch")
    base["reload_logits_max_delta"] = delta
    dev = read_jsonl(opt.data / "dev.jsonl")
    if len(dev) != 720 or not all(r["split"] == "dev" for r in dev):
        raise ValueError("dev split")
    base.update(
        predict(model, dev, prepare(tokenizer, dev, False), tokenizer, opt.mode, out, micro)
    )
    save(out / "receipt.json", dict(base, status="complete", finished=time.time()))


if __name__ == "__main__":
    main()
