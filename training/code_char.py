import argparse
import hashlib
import json
import random
import re
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class CharMask(nn.Module):
    def __init__(self, size, pooled):
        super().__init__()
        self.pooled = pooled
        self.embedding = nn.Embedding(size, 32, padding_idx=0)
        self.layers = nn.ModuleList(
            nn.Conv1d(32, 32, 5, padding=2 * d, dilation=d) for d in (1, 2, 4, 8)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(32) for _ in self.layers)
        self.context = nn.Linear(64, 32)
        self.readout = nn.Linear(32, 1)

    def forward(self, x):
        mask = (x > 0).unsqueeze(-1)
        h = self.embedding(x)
        for layer, norm in zip(self.layers, self.norms, strict=True):
            z = layer(h.transpose(1, 2)).transpose(1, 2)
            h = norm(h + F.gelu(z)) * mask
        if self.pooled:
            mean = h.sum(1) / mask.sum(1)
            peak = h.masked_fill(~mask, -torch.inf).amax(1)
            gate = self.context(torch.cat([mean, peak], 1))
            h = h * (1 + gate.tanh().unsqueeze(1))
        return self.readout(h).squeeze(-1)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(root, mode):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    order = random.Random(42)
    dest = root / "char" / mode
    dest.mkdir(parents=True, exist_ok=False)
    frozen = json.loads((root / "data/manifest.json").read_text())["sha256"]

    def load(name):
        path = root / "data" / name
        if sha(path) != frozen[name]:
            raise ValueError(name)
        return list(map(json.loads, path.read_text().splitlines()))

    train = load("train.jsonl")
    vocab = {c: i for i, c in enumerate(sorted(set("".join(r["text"] for r in train))), 2)}

    def encode(text):
        return torch.tensor([vocab.get(c, 1) for c in text])

    def target(row):
        y = torch.zeros(len(row["text"]))
        for s in row["spans"]:
            y[s["start"] : s["end"]] = 1
        return y

    def pad(batch):
        return nn.utils.rnn.pad_sequence(batch, batch_first=True)

    def make():
        return CharMask(len(vocab) + 2, mode == "global")

    model = make()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    samples = [(encode(r["text"]), target(r)) for r in train]
    indices = list(range(len(train)))
    steps = 0
    history = []
    digest = hashlib.sha256()
    start = time.monotonic()
    for epoch in range(4):
        order.shuffle(indices)
        for pos in range(0, len(train), 32):
            batch = indices[pos : pos + 32]
            digest.update("".join(train[i]["id"] for i in batch).encode())
            x = pad([samples[i][0] for i in batch])
            y = pad([samples[i][1] for i in batch])
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(
                model(x), y, pos_weight=torch.tensor(3.0), reduction="none"
            )[x != 0].mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            steps += 1
            history.append(loss.item())
        print(epoch, steps, sum(history[-90:]) / 90, time.monotonic() - start, flush=True)
    elapsed = time.monotonic() - start
    ckpt = dest / "model.pt"
    torch.save(dict(state=model.state_dict(), vocab=vocab, mode=mode), ckpt)
    loaded = make()
    loaded.load_state_dict(torch.load(ckpt, weights_only=True)["state"])
    dev = load("dev.jsonl")
    out = dest / "predictions.jsonl"
    with torch.inference_mode(), out.open("x") as f:
        torch.testing.assert_close(model.eval()(x), loaded.eval()(x), rtol=0, atol=0)
        for pos in range(0, len(dev), 32):
            rows = dev[pos : pos + 32]
            preds = loaded(pad([encode(r["text"]) for r in rows]))
            if not torch.isfinite(preds).all():
                raise ValueError("nonfinite predictions")
            for row, pred in zip(rows, preds, strict=True):
                bits = "".join(map(str, (pred[: len(row["text"])] >= 0).int().tolist()))
                spans = [
                    dict(start=m.start(), end=m.end(), label="MASK")
                    for m in re.finditer("1+", bits)
                ]
                print(json.dumps(dict(id=row["id"], native_spans=spans, spans=[])), file=f)
    receipt = dict(
        mode=mode,
        seed=42,
        code=sha(Path(__file__)),
        data=frozen,
        torch=torch.__version__,
        steps=steps,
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
    parser.add_argument("mode", choices=["local", "global"])
    args = parser.parse_args()
    run(args.root, args.mode)
