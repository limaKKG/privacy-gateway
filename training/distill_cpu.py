import hashlib
import random
import sys
import time
import unicodedata

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from training.distill_data import OUT, SECOND, THIRD, mixture, order, read, sha, train, write

ARMS = ("hard", "soft", "gated")
SEEDS = (42, 43, 44)
SHAPE = {
    x: i
    for i, x in enumerate(
        "Lu Ll Lt Lm Lo Mn Mc Me Nd Nl No Pc Pd Ps Pe Pi Pf Po Sm Sc Sk So Zs Zl Zp Cc Cf Cs Co Cn".split(),
        1,
    )
}


class Student(nn.Module):
    def __init__(self, size, context=False):
        super().__init__()
        self.char = nn.Embedding(size, 32, padding_idx=0)
        self.shape = nn.Embedding(len(SHAPE) + 1, 32, padding_idx=0)
        self.layers = nn.ModuleList(
            nn.Conv1d(32, 32, 5, padding=2 * d, dilation=d) for d in (1, 2, 4, 8)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(32) for _ in self.layers)
        self.head = nn.Linear(32, 1)

        self.context = nn.Linear(64, 1) if context else None

    def forward(self, x, with_doc=False):
        mask = x[:, :, :1] != 0
        h = self.char(x[:, :, 0]) + self.shape(x[:, :, 1])
        for layer, norm in zip(self.layers, self.norms, strict=True):
            z = layer(h.transpose(1, 2)).transpose(1, 2)
            h = norm(h + F.gelu(z)) * mask
        z = self.head(h).squeeze(-1)
        doc = None
        if self.context is not None:
            avg = h.sum(1) / mask.sum(1)
            peak = h.masked_fill(~mask, -torch.inf).amax(1)
            doc = self.context(torch.cat([avg, peak], 1))
            z = z + doc.clamp_max(0)
        return (z, doc) if with_doc else z


def encode(text, vocab):
    return torch.tensor([(vocab.get(c, 1), SHAPE[unicodedata.category(c)]) for c in text])


def label(r):
    y = torch.zeros(len(r["text"]))
    for s in r["spans"]:
        y[s["start"] : s["end"]] = 1
    return y


def objective(arm, z, y, t, mask):
    h = F.binary_cross_entropy_with_logits(z, y, reduction="none") * (1 + 2 * y)
    if arm in ("margin", "context"):
        h = h + 0.25 * y * (t > 0) * F.relu(t.clamp(0, 4) - z).square()
    elif arm in ("soft", "gated"):
        soft = F.binary_cross_entropy_with_logits(z / 2, torch.sigmoid(t / 2), reduction="none")
        mixed = 0.75 * h + soft
        h = mixed if arm == "soft" else torch.where((t >= 0) == y.bool(), mixed, h)
    return (h * mask).sum() / mask.sum()


def run(seed, stage="d1"):
    second = stage in ("d2", "d3")
    context = stage == "d3"
    if seed not in SEEDS:
        raise ValueError(seed)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cache = SECOND if second else OUT
    dest = THIRD if context else cache
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / f"{seed}.lock").exists() or any(dest.glob(f"*-{seed}.json")):
        raise FileExistsError("choose a fresh DISTILL_ROOT")
    data = mixture() if second else train()
    meta = read(cache / "cache.json")
    if meta["order"] != order(data) or sha(cache / "teacher.npy") != meta["sha256"]:
        raise ValueError("teacher order or digest")
    (dest / f"{seed}.lock").touch(exist_ok=False)
    teacher = torch.from_numpy(np.load(cache / "teacher.npy"))
    vocab = {c: i for i, c in enumerate(sorted(set("".join(r["text"] for r in data))), 2)}
    if second:
        vocab = read(OUT / "vocab.json")
    if seed == SEEDS[0]:
        write(dest / "vocab.json", vocab)
    x = nn.utils.rnn.pad_sequence([encode(r["text"], vocab) for r in data], batch_first=True)
    y = nn.utils.rnn.pad_sequence([label(r) for r in data], batch_first=True)
    rng = random.Random(seed)
    plan = []
    for _ in range(4):
        ids = list(range(len(data)))
        rng.shuffle(ids)
        batches = []
        for j in range(0, len(ids), 512):
            local = sorted(ids[j : j + 512], key=lambda i: len(data[i]["text"]))
            batches.extend(local[k : k + 32] for k in range(0, len(local), 32))
        rng.shuffle(batches)
        plan.append(batches)
    arms = ("context",) if context else ("mix", "margin") if second else ARMS
    for arm in arms:
        torch.manual_seed(seed)
        model = Student(len(vocab) + 2, context)
        initial = hashlib.sha256(
            b"".join(v.detach().numpy().tobytes() for v in model.parameters())
        ).hexdigest()
        shared = hashlib.sha256(
            b"".join(
                v.detach().numpy().tobytes()
                for k, v in model.named_parameters()
                if not k.startswith("context.")
            )
        ).hexdigest()
        if context and shared != read(SECOND / f"margin-{seed}.json")["initial"]:
            raise ValueError("unmatched initial weights")
        opt = torch.optim.AdamW(model.parameters(), lr=0.003)
        start = time.monotonic()
        losses = []
        for epoch, batches in enumerate(plan):
            total = 0.0
            for ids in batches:
                n = max(len(data[i]["text"]) for i in ids)
                batch = x[ids, :n]
                opt.zero_grad(set_to_none=True)
                z, doc = model(batch, with_doc=True)
                loss = objective(arm, z, y[ids, :n], teacher[ids, :n], batch[:, :, 0] != 0)
                if doc is not None:
                    loss = loss + 0.1 * F.binary_cross_entropy_with_logits(
                        doc, y[ids, :n].amax(1, keepdim=True)
                    )
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
                opt.step()
                total += loss.item()
            losses.append(total / len(batches))
            print(seed, arm, epoch, losses[-1], time.monotonic() - start, flush=True)
        dst = dest / f"{arm}-{seed}.safetensors"
        save_file(model.state_dict(), dst)
        replay = Student(len(vocab) + 2, context)
        replay.load_state_dict(load_file(dst))
        with torch.inference_mode():
            torch.testing.assert_close(model(batch), replay(batch), rtol=0, atol=0)
        final = hashlib.sha256(
            b"".join(v.detach().numpy().tobytes() for v in model.parameters())
        ).hexdigest()
        if final == initial:
            raise ValueError("no update")
        write(
            dst.with_suffix(".json"),
            dict(
                arm=arm,
                seed=seed,
                initial=initial,
                shared=shared,
                final=final,
                steps=sum(map(len, plan)),
                plan=hashlib.sha256(str(plan).encode()).hexdigest(),
                train_order=order(data),
                parameters=sum(p.numel() for p in model.parameters()),
                loss=losses,
                seconds=time.monotonic() - start,
                sha256=sha(dst),
                bytes=dst.stat().st_size,
                torch=torch.__version__,
                reload_max_delta=0,
            ),
        )


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        raise ValueError("supply seed and optional stage")
    stage = sys.argv[2] if len(sys.argv) > 2 else "d1"
    if stage not in ("d1", "d2", "d3"):
        raise ValueError(stage)
    run(int(sys.argv[1]), stage)
