import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from fit import (
    ARMS,
    DST,
    SEEDS,
    Net,
    encode,
    guard,
    inputs,
    load_file,
    load_teacher,
    read,
    sha,
    write,
)

OUT = Path("evidence")
CANDIDATE = "dual_pair-42"


def baseline():
    from privacy_gateway.research import baselines as b

    b.LOCK_PATH = Path("baselines/model-lock.json")
    b.LABEL_PATH = Path("baselines/label-policy.json")
    lock, labels = b.read_settings()
    return b.OPFAdapter("opf_model", lock["models"]["opf"], labels, "cuda", 3)


def model(tag, vocab):
    m = Net(len(vocab) + 2).cuda().eval()
    p = DST / f"{tag}.safetensors"
    if sha(p) != read(DST / "trained.json")[p.name]:
        raise ValueError(tag)
    m.load_state_dict(load_file(p))
    return m


def spans(mask):
    return np.flatnonzero(np.diff(mask, prepend=False, append=False)).reshape(-1, 2).tolist()


def student(m, vocab, t):
    _, _, d, p = m(encode(t, vocab)[None].cuda())
    q = torch.cat([p, d.sigmoid()], dim=1)[0].cpu().numpy()
    if not np.isfinite(q).all():
        raise ValueError("nonfinite")
    return q[:-1] >= 0.5, float((4 * q * (1 - q)).max())


def edge(tok, m, t):
    from training.code_mask import forward, pack, prepare

    f = prepare(tok, [dict(id="input", text=t)], False)
    z = forward(m, pack(f, [0], tok.pad_token_id, "cuda"), "edges")
    if not torch.isfinite(z).all():
        raise ValueError("nonfinite")
    return z[0].cpu().numpy() >= 0


def emit(tag, rows, fn):
    path = OUT / f"{tag}.jsonl.gz"
    if not rows or path.exists():
        raise ValueError(tag)
    for t in ["Check the fixture.", "Проверь тестовый пример.", 'const user = "example";']:
        fn(t, None)
    failures = 0
    with gzip.open(path, "xt") as f:
        for i, r in enumerate(rows):
            if i % 100 == 0:
                guard()
            t = r["text"]
            torch.cuda.synchronize()
            clock = time.perf_counter_ns()
            try:
                bounds, flags = fn(t, r["id"])
                if any(not (0 <= a < b <= len(t)) for a, b in bounds):
                    raise ValueError("range")
            except Exception as exc:
                if isinstance(exc, torch.cuda.OutOfMemoryError):
                    raise
                failures += 1
                bounds, flags = [], dict(error=type(exc).__name__)
            torch.cuda.synchronize()
            elapsed = (time.perf_counter_ns() - clock) / 1e6
            print(
                json.dumps(dict(id=r["id"], bounds=bounds, ms=elapsed, **flags), allow_nan=False),
                file=f,
            )
    write(OUT / f"{tag}.json", dict(n=len(rows), errors=failures, digest=sha(path)))
    print(tag, len(rows), failures, flush=True)


def tiny(m, vocab):
    def call(t, key):
        pred, u = student(m, vocab, t)
        return spans(pred), dict(uncertainty=u)

    return call


def opf(m):
    def call(t, key):
        x = m.predict(t, {})
        return [[s["start"], s["end"]] for s in x["native_spans"]], {}

    return call


@torch.inference_mode()
def run(phase):
    guard()
    OUT.mkdir(exist_ok=True)
    vocab = read(DST / "vocab.json")
    weights = read(DST / "trained.json")
    if len(weights) != len(ARMS) * len(SEEDS):
        raise ValueError("incomplete")
    for seed in SEEDS:
        receipts = [read(DST / f"{a}-{seed}.json") for a in ARMS]
        if len({(d["initial"], d["plan"], d["steps"]) for d in receipts}) != 1 or any(
            d["steps"] != 360
            or d["reload_max_delta"] != 0
            or d["sha256"] != weights[d["tag"] + ".safetensors"]
            for d in receipts
        ):
            raise ValueError("unmatched")
    if phase == "check":
        m = baseline()
        fn = opf(m)
        for t in (
            "This email is kim@example.org",
            "Проверь test@example.org",
            "def f(x): return x",
        ):
            fn(t, None)
        write(
            OUT / "probe.json",
            dict(
                snapshot=sha(DST / "trained.json"),
                source=sha(Path(__file__)),
                opf=sha(Path("opf_model/manifest.json")),
                vocab=sha(DST / "vocab.json"),
            ),
        )
        print("OPF CUDA smoke passed")
        return
    if phase == "dev":
        rows = [{k: r[k] for k in ("id", "text")} for r in inputs("dev")]
        for seed in SEEDS:
            for a in ARMS:
                tag = f"{a}-{seed}"
                emit("dev-" + tag, rows, tiny(model(tag, vocab), vocab))
        small = model(CANDIDATE, vocab)
        tok, teacher = load_teacher("edges")
        route = set()

        def cascade(t, key):
            pred, u = student(small, vocab, t)
            called = u >= 0.96
            if called:
                pred |= edge(tok, teacher, t)
                if key is not None:
                    route.add(key)
            return spans(pred), dict(called=called, uncertainty=u)

        emit("route", rows, cascade)
        matched = set(sorted(r["id"] for r in rows)[: len(route)])

        def control(t, key):
            pred, _ = student(small, vocab, t)
            called = key in matched
            if called:
                pred |= edge(tok, teacher, t)
            return spans(pred), dict(called=called)

        emit("matched", rows, control)
        matched = {r["id"] for r in rows}
        emit("always", rows, control)
        emit("edges", rows, lambda t, k: (spans(edge(tok, teacher, t)), {}))
        write(OUT / "dev-complete.json", dict(routed=len(route), total=len(rows)))
        return
    if phase != "blind":
        raise ValueError(phase)
    probe = read(OUT / "probe.json")
    if probe != dict(
        snapshot=sha(DST / "trained.json"),
        source=sha(Path(__file__)),
        opf=sha(Path("opf_model/manifest.json")),
        vocab=sha(DST / "vocab.json"),
    ):
        raise RuntimeError("freeze changed")
    if sha(Path("blind.jsonl")) != read(Path("panel.json"))["blind"]:
        raise ValueError("blind digest")
    rows = list(map(json.loads, Path("blind.jsonl").read_text().splitlines()))
    if len(set(r["id"] for r in rows)) != 2488 or any(set(r) != {"id", "text"} for r in rows):
        raise ValueError("blind format")
    (OUT / "blind.lock").touch(exist_ok=False)
    emit("blind-opf", rows, opf(baseline()))
    emit("blind-" + CANDIDATE, rows, tiny(model(CANDIDATE, vocab), vocab))
    subset = set(read(Path("stress-ids.json")))
    stress = [r for r in rows if r["id"] in subset]
    if len(stress) != 288:
        raise ValueError("stress ids")
    for seed in SEEDS:
        for a in ARMS:
            tag = f"{a}-{seed}"
            if tag != CANDIDATE:
                emit("stress-" + tag, stress, tiny(model(tag, vocab), vocab))
    write(
        OUT / "blind-complete.json",
        dict(
            inputs=sha(Path("blind.jsonl")),
            predictions={p.name: sha(p) for p in OUT.glob("*.jsonl.gz")},
        ),
    )


if __name__ == "__main__":
    run(sys.argv[1])
