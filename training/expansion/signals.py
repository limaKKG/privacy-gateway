import argparse
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import torch
from torch import nn

if __package__:
    from . import methods
else:
    import methods

CATEGORIES = "Lu Ll Lt Lm Lo Mn Mc Me Nd Nl No Pc Pd Ps Pe Pi Pf Po Sm Sc Sk So Zs Zl Zp Cc Cf Cs Co Cn".split()
CODES = {v: i + 1 for i, v in enumerate(CATEGORIES)}
SEPARATORS = (
    " \t",
    "\r\n",
    '"',
    "'",
    chr(96),
    "\\",
    "/",
    ":",
    "=",
    "@",
    "&?",
    "%",
    "#",
    ";,",
    ".-_",
    "+",
    "([{<",
    ")]}>",
    "|",
    "$",
    "*!",
    "~^",
)
ROLES = {v: i + 1 for i, group in enumerate(SEPARATORS) for v in group}
WIDTH = 7
VOCAB = 194


def encode(text):
    if not text:
        raise ValueError("Empty signal input")
    data = np.zeros((len(text), WIDTH), dtype=np.int64)
    kinds = np.fromiter(map(CODES.__getitem__, map(unicodedata.category, text)), np.int64)
    roles = np.fromiter((ROLES.get(c, 0) for c in text), np.int64)
    for pos, arr in ((0, kinds), (3, roles)):
        data[:, pos] = arr
        data[1:, pos + 1] = arr[:-1]
        data[:-1, pos + 2] = arr[1:]
    for match in re.finditer(r"\\+", text):
        data[match.start() + 1 : match.end() + 1 : 2, 6] = 1
    data += np.arange(WIDTH) * 32
    return data


class SignalEmbedding(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.extra = nn.Embedding.from_pretrained(
            base.weight.new_zeros(VOCAB, base.embedding_dim), freeze=False
        )

    def forward(self, ids):
        if ids.size(-1) != 5 + WIDTH:
            raise ValueError("Signal shape mismatch")
        context = self.extra(ids[..., 5:]).sum(-2, keepdim=True)
        return self.base(ids[..., :5]) + context * (WIDTH**-0.5)


def build(arch, path, seed, device, features=False):
    model, tok = methods.build(arch, path, seed, device)
    if features:
        model.char = SignalEmbedding(model.char)
    return model, tok


def batch(documents, tok, device, features=False):
    x, targets, stats = methods.batch(documents, tok, device)
    if features:
        chars, valid, tokens = x
        data = np.zeros((*valid.shape, WIDTH), dtype=np.int64)
        for i, r in enumerate(documents):
            text = r["text"]
            data[i, : len(text)] = encode(text)
        x = torch.cat((chars, torch.from_numpy(data).to(device)), -1), valid, tokens
    return x, targets, stats


def counts(y, predicted, valid):
    gold, first, last = methods.boundaries(y)
    guess, starts, ends = methods.boundaries(predicted.masked_fill(~valid, 0))
    secret = gold == 1
    positive = gold > 0
    masked = guess > 0
    clean = ~positive.any(1)
    group = first.long().cumsum(1)
    mismatch = (~masked | (first != starts) | (last != ends)) & secret
    errors = group.new_zeros((len(y), y.shape[1] + 1))
    errors.scatter_add_(1, group, mismatch.long())
    exact = first & secret & (errors.gather(1, group) == 0)
    return {
        "secret_missed": (secret & ~masked).any(1).sum(),
        "secret_docs": secret.any(1).sum(),
        "secret_exact": exact.sum(),
        "secret_typed": (exact & (guess == 1)).sum(),
        "secrets": (first & secret).sum(),
        "missed": (positive & ~masked).any(1).sum(),
        "positive": (~clean).sum(),
        "clean_changed": (clean & masked.any(1)).sum(),
        "clean": clean.sum(),
        "extra": (masked & ~positive).sum(),
        "outside": (valid & ~positive).sum(),
        "perfect_binary": (positive == masked).all(1).sum(),
    }


def rates(total):
    c = {k: int(v) for k, v in total.items()}
    for key in ("secret_docs", "secrets", "positive", "clean", "outside"):
        if c.get(key, 0) <= 0:
            raise ValueError(f"Validation lacks {key}")
    leak = c["secret_missed"] / c["secret_docs"]
    exact = c["secret_exact"] / c["secrets"]
    error = c["missed"] / c["positive"]
    clean = c["clean_changed"] / c["clean"]
    excess = c["extra"] / c["outside"]
    score = 1 - (0.40 * leak + 0.25 * (1 - exact) + 0.15 * error + 0.10 * clean + 0.10 * excess)
    return dict(
        score=score,
        leak=leak,
        exact=exact,
        missed=error,
        clean=clean,
        excess=excess,
        typed=c["secret_typed"] / c["secrets"],
        counts=c,
    )


@torch.inference_mode()
def evaluate(model, tok, records, device, features=False, batch_size=4, check=None):
    if (
        not records
        or batch_size <= 0
        or any(
            r.get("split", "train") != "train" or r.get("supervision") != "complete"
            for r in records
        )
    ):
        raise ValueError("Training-fold checks require fully supervised train records")
    prior = model.training
    total = {}
    try:
        model.eval()
        for i in range(0, len(records), batch_size):
            if check:
                check()
            docs = records[i : i + batch_size]
            x, (y, valid, _), _ = batch(docs, tok, device, features)
            logits = model(*x)
            if (
                logits.shape != (*y.shape, 2 * len(methods.LABELS) - 1)
                or not torch.isfinite(logits).all()
            ):
                raise ValueError("Invalid validation logits")
            for k, v in counts(y, logits.argmax(-1), valid).items():
                total[k] = total.get(k, 0) + v
        return rates(total)
    finally:
        model.train(prior)


def audit(path, digest):
    methods.verify(path, digest)
    histogram = np.zeros(VOCAB, dtype=np.int64)
    length = docs = 0
    with path.open(encoding="utf-8") as rows:
        for line in rows:
            row = json.loads(line)
            if row["split"] != "train" or row["fold"] not in (0, 1, 2):
                raise ValueError("Signal audit is train-only")
            data = encode(row["text"])
            docs += 1
            length += len(row["text"])
            histogram += np.bincount(data.ravel(), minlength=VOCAB)
    methods.verify(path, digest)
    if not docs or histogram.sum() != length * WIDTH:
        raise ValueError("Incomplete feature projection")
    return dict(
        input_sha256=digest,
        code_sha256=methods.sha(Path(__file__)),
        unicode=unicodedata.unidata_version,
        documents=docs,
        codepoints=length,
        features=WIDTH,
        vocabulary=VOCAB,
        occupied=int((histogram > 0).sum()),
        escape_odd=int(histogram[-1]),
        histogram=histogram.tolist(),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--input", type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    args = cli.parse_args()
    print(json.dumps(audit(args.input, args.sha256), indent=2))
