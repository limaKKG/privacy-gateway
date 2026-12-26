import gc
import hashlib
import json
import os
import random
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from training.code_pairs import align
from training.distill_cpu import Student, encode, label
from training.distill_data import read, sha, write

ROOT = Path(os.environ.get("C1_STUDY_ROOT", "../codex-study"))
DST = Path("artifacts")
ARMS = ("hard", "one", "dual", "one_shuffle", "one_pair", "dual_shuffle", "dual_pair")
SEEDS = (42, 43, 44)
TRAIN = "1bbdf5c5a03286fcadd25dff1f603efdeaf97f715dc5c3580dd43135cf7e4ee3"
DEV = "80615224e591bcf0cf8a2cb824ee7a5270543d4d5c114ad7bb87c35d112c3d40"
PINS = {
    "edges": "4a66f7d4859be3f2981d186f99bb2adb7a4afe2e108528f75c947d5b6ce9a145",
    "both": "db084cd52a5fddc2c682a0a6c64fd9e3a676f234ea1fffa5af7e14492b1a7400",
}


def guard():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    if time.time() > int(os.environ["C1_DEADLINE_UNIX"]) or time.time() - Path("heartbeat").stat().st_mtime > 100:
        raise RuntimeError("budget watchdog")
    torch.set_num_threads(3)


def inputs(split):
    p = ROOT / f"data/{split}.jsonl"
    if sha(p) != {"train": TRAIN, "dev": DEV}[split]:
        raise ValueError(split)
    rows = list(map(json.loads, p.read_text().splitlines()))
    if len(set(r["id"] for r in rows)) != len(rows) or any(r["split"] != split for r in rows):
        raise ValueError("input ids")
    return rows


class Net(Student):
    def __init__(self, n):
        super().__init__(n, True)
        self.head = nn.Linear(32, 2)

    def forward(self, x):
        mask = x[:, :, :1] != 0
        h = self.char(x[:, :, 0]) + self.shape(x[:, :, 1])
        for layer, norm in zip(self.layers, self.norms, strict=True):
            h = norm(h + F.gelu(layer(h.transpose(1, 2)).transpose(1, 2))) * mask
        doc = self.context(
            torch.cat([h.sum(1) / mask.sum(1), h.masked_fill(~mask, -torch.inf).amax(1)], 1)
        )
        a, s = self.head(h).unbind(-1)
        ordinary = a.sigmoid() * doc.sigmoid()
        prob = torch.maximum(ordinary, s.sigmoid())
        return a, s, doc, prob


def load_teacher(mode):
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    d = ROOT / f"jobs/{mode}-42"
    info = read(d / "receipt.json")
    if info["data"]["train.jsonl"] != TRAIN or info["files"]["model.safetensors"] != PINS[mode]:
        raise ValueError(mode)
    for k, v in info["files"].items():
        if sha(d / "checkpoint" / k) != v:
            raise ValueError(k)
    tok = AutoTokenizer.from_pretrained(
        d / "checkpoint", local_files_only=True, trust_remote_code=False
    )
    model = (
        AutoModelForTokenClassification.from_pretrained(
            d / "checkpoint",
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            reference_compile=False,
            attn_implementation="sdpa",
            torch_dtype=torch.float32,
        )
        .cuda()
        .eval()
    )
    return tok, model


@torch.inference_mode()
def teacher(mode, rows, n):
    from training.code_mask import forward, pack, prepare

    tok, model = load_teacher(mode)
    features = prepare(tok, [dict(id=r["id"], text=r["text"]) for r in rows], False)
    indices = sorted(range(len(rows)), key=lambda i: len(features[i][0]))
    logits = torch.zeros(len(rows), n, device="cuda")
    for start in range(0, len(indices), 32):
        batch = indices[start : start + 32]
        z = forward(model, pack(features, batch, tok.pad_token_id, "cuda"), mode)
        logits[batch, : z.shape[1]] = z
    if not torch.isfinite(logits).all():
        raise ValueError("teacher")
    return logits.cpu()


def loss(arm, out, y, secret, ordinary, aligned, teacher_scores, mask):
    a, s, d, p = out

    def bce(logits, target, weight):
        return F.binary_cross_entropy_with_logits(logits, target, reduction="none") * (
            1 + weight * target
        )

    def mean(z):
        return (z * mask).sum() / mask.sum()

    z = torch.logit(p, eps=1e-6)
    total = mean(bce(a, ordinary, 2) + bce(s, secret, 4) + bce(z, y, 2))
    total = total + 0.5 * F.binary_cross_entropy_with_logits(d[:, 0], ordinary.amax(1))
    if arm != "hard":
        soft = teacher_scores[0] if arm.startswith("one") else teacher_scores.mean(0)
        total = total + 0.4 * mean(bce(z / 2, soft, 0))
    if "_" in arm:

        def peak(q, m):
            return (
                torch.logsumexp((q * 4).masked_fill(~m, -1e5), dim=1) - m.sum(1).float().log()
            ) / 4

        low = -peak(-z[::2], aligned[::2])
        high = peak(z[1::2], aligned[1::2])
        if arm.endswith("shuffle"):
            high = high.roll(1)
        total = total + 0.15 * F.softplus(3 - low + high).mean()
    return total


def model_hash(m):
    return hashlib.sha256(
        b"".join(p.detach().cpu().numpy().tobytes() for p in m.parameters())
    ).hexdigest()


def run():
    guard()
    if Path("blind.jsonl").exists():
        raise ValueError("blind inputs present")
    DST.mkdir(exist_ok=False)
    rows = inputs("train")
    pairs = align(rows)
    vocab = {c: i for i, c in enumerate(sorted(set("".join(r["text"] for r in rows))), 2)}
    write(DST / "vocab.json", vocab)

    def pad(seq):
        return nn.utils.rnn.pad_sequence(seq, batch_first=True).cuda()

    x = pad([encode(r["text"], vocab) for r in rows])
    y = pad([label(r) for r in rows])
    secret = pad(
        [label(dict(r, spans=[s for s in r["spans"] if s["label"] == "SECRET"])) for r in rows]
    )
    ordinary = y - secret
    targets = dict(v for pair in pairs for v in pair)
    aligned = pad([targets[i] for i in range(len(rows))])
    logits = torch.stack([teacher(mode, rows, x.shape[1]) for mode in PINS])
    soft = (logits / 2).sigmoid().cuda()
    write(
        DST / "environment.json",
        dict(
            torch=torch.__version__,
            cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(),
            train=TRAIN,
            teacher=PINS,
            teacher_logits=hashlib.sha256(logits.numpy().tobytes()).hexdigest(),
            source=sha(Path(__file__)),
        ),
    )
    print("teacher cache complete", flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    for seed in SEEDS:
        rng = random.Random(seed)
        schedule = []
        for _ in range(4):
            order = list(range(len(pairs)))
            rng.shuffle(order)
            schedule.extend(
                [
                    [i for k in order[j : j + 16] for i, _ in pairs[k]]
                    for j in range(0, len(order), 16)
                ]
            )
        batches = torch.tensor(schedule, device="cuda")
        digest = hashlib.sha256(batches.cpu().numpy().tobytes()).hexdigest()
        initial = None
        for arm in ARMS:
            guard()
            torch.manual_seed(seed)
            m = Net(len(vocab) + 2).cuda()
            start = model_hash(m)
            if initial is not None and initial != start:
                raise RuntimeError("unpaired")
            initial = start
            opt = torch.optim.AdamW(m.parameters(), lr=0.003, fused=True)
            losses = []
            clock = time.perf_counter()
            for step, ids in enumerate(batches, 1):
                opt.zero_grad(set_to_none=True)
                value = loss(
                    arm,
                    m(x[ids]),
                    y[ids],
                    secret[ids],
                    ordinary[ids],
                    aligned[ids],
                    soft[:, ids],
                    x[ids, :, 0] != 0,
                )
                value.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
                opt.step()
                losses.append(value.detach())
                if step % 90 == 0:
                    guard()
            series = torch.stack(losses).reshape(4, -1).mean(1)
            if not torch.isfinite(series).all() or model_hash(m) == initial:
                raise ValueError("fit failed")
            tag = f"{arm}-{seed}"
            path = DST / f"{tag}.safetensors"
            save_file(m.state_dict(), path)
            replay = Net(len(vocab) + 2).cuda()
            replay.load_state_dict(load_file(path))
            with torch.inference_mode():
                torch.testing.assert_close(m(x[ids])[-1], replay(x[ids])[-1], rtol=0, atol=0)
            receipt = dict(
                tag=tag,
                sha256=sha(path),
                initial=initial,
                plan=digest,
                seed=seed,
                steps=step,
                epoch_loss=series.tolist(),
                seconds=time.perf_counter() - clock,
                reload_max_delta=0,
                bytes=path.stat().st_size,
            )
            write(path.with_suffix(".json"), receipt)
            print(tag, step, receipt["epoch_loss"][-1], receipt["seconds"], flush=True)
    write(DST / "trained.json", {p.name: sha(p) for p in sorted(DST.glob("*.safetensors"))})


if __name__ == "__main__":
    run()
