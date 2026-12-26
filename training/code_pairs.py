import argparse
import hashlib
import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from training.code_char import CharMask, sha


def align(rows):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["pair_id"]].append(i)
    pairs = []
    for group in groups.values():
        a, b = sorted(group, key=lambda i: -len(rows[i]["spans"]))
        u, v = rows[a], rows[b]
        private = torch.zeros(len(u["text"]), dtype=torch.bool)
        public = torch.zeros(len(v["text"]), dtype=torch.bool)
        for span in u["spans"]:
            if span["label"] == "SECRET":
                continue
            start, end = span["start"], span["end"]
            private[start:end] = True
            value = u["text"][start:end]
            for m in re.finditer(re.escape(value), v["text"]):
                public[m.start() : m.end()] = True
        if not private.any() or private.sum() != public.sum():
            raise ValueError("unmatched surfaces")
        if any(public[s["start"] : s["end"]].any() for s in v["spans"]):
            raise ValueError("overlapping mandatory span")
        pairs.append(((a, private), (b, public)))
    if len(pairs) != 1440:
        raise ValueError("pair count")
    return pairs


def run(root, mode, seed):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    dest = root / "char" / f"{mode}-{seed}"
    dest.mkdir(parents=True, exist_ok=False)
    frozen = json.loads((root / "data/manifest.json").read_text())["sha256"]

    def load(name):
        p = root / "data" / (name + ".jsonl")
        if sha(p) != frozen[p.name]:
            raise ValueError(name)
        return list(map(json.loads, p.read_text().splitlines()))

    train = load("train")
    vocab = {c: i for i, c in enumerate(sorted(set("".join(r["text"] for r in train))), 2)}

    def encode(text):
        return torch.tensor([vocab.get(c, 1) for c in text])

    def pad(batch):
        return torch.nn.utils.rnn.pad_sequence(batch, batch_first=True)

    def target(row):
        y = torch.zeros(len(row["text"]))
        for span in row["spans"]:
            y[span["start"] : span["end"]] = 1
        return y

    pairs = align(train)
    samples = [(encode(r["text"]), target(r)) for r in train]
    order = random.Random(42)
    model = CharMask(len(vocab) + 2, True)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    digest = hashlib.sha256()
    history = []
    start = time.monotonic()
    for epoch in range(4):
        order.shuffle(pairs)
        for k in range(0, len(pairs), 16):
            batch = [e for pair in pairs[k : k + 16] for e in pair]
            digest.update("".join(train[i]["id"] for i, _ in batch).encode())
            x = pad([samples[i][0] for i, _ in batch])
            y = pad([samples[i][1] for i, _ in batch])
            opt.zero_grad(set_to_none=True)
            z = model(x)
            base = F.binary_cross_entropy_with_logits(
                z, y, pos_weight=torch.tensor(3.0), reduction="none"
            )[x != 0].mean()
            region = pad([m for _, m in batch])
            means = (z * region).sum(1) / region.sum(1)
            rank = F.softplus(1 - means[::2] + means[1::2]).mean()
            loss = base + (0.1 if mode == "rank" else 0.0) * rank
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            history.append([base.item(), rank.item()])
        print(mode, seed, epoch, history[-1], time.monotonic() - start, flush=True)
    elapsed = time.monotonic() - start
    ckpt = dest / "model.pt"
    torch.save(dict(state=model.state_dict(), vocab=vocab, mode=mode), ckpt)
    loaded = CharMask(len(vocab) + 2, True)
    loaded.load_state_dict(torch.load(ckpt, weights_only=True)["state"])
    dev = load("dev")
    out = dest / "predictions.jsonl"
    with torch.inference_mode(), out.open("x") as f:
        torch.testing.assert_close(model.eval()(x), loaded.eval()(x), rtol=0, atol=0)
        for row in dev:
            z = loaded(encode(row["text"]).unsqueeze(0))[0]
            if not torch.isfinite(z).all():
                raise ValueError("nonfinite predictions")
            bits = "".join(map(str, (z >= 0).int().tolist()))
            spans = [
                dict(start=m.start(), end=m.end(), label="MASK") for m in re.finditer("1+", bits)
            ]
            print(json.dumps(dict(id=row["id"], native_spans=spans, spans=[])), file=f)
    receipt = dict(
        mode=mode,
        seed=seed,
        code=sha(Path(__file__)),
        network=sha(Path("training/code_char.py")),
        data=frozen,
        torch=torch.__version__,
        steps=len(history),
        train_seconds=elapsed,
        train_order=digest.hexdigest(),
        weights=sha(ckpt),
        predictions_sha256=sha(out),
        losses=history,
    )
    (dest / "receipt.json").write_text(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("mode", choices=["paired", "rank"])
    parser.add_argument("seed", type=int, choices=[42, 43, 44])
    args = parser.parse_args()
    run(args.root, args.mode, args.seed)
