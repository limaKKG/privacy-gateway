import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from safetensors.torch import load_file

if __package__:
    from . import adaptive, campaign, methods, signals
else:
    import adaptive
    import campaign
    import methods
    import signals

RELEASE = "6d6858602f2cc86bfc14a196791657f691631bc1fa9b19caa2439d626fa3392d"


COUNTS = {
    "secret_missed",
    "secret_docs",
    "secret_exact",
    "secret_typed",
    "secrets",
    "missed",
    "positive",
    "clean_changed",
    "clean",
    "extra",
    "outside",
    "perfect_binary",
}


def check_configuration(job, trial, r, contract):
    a = r["args"]
    design = campaign.design
    settings = {k: design.settings("S01", h=k) for k in design.SFT}
    settings.update({k: design.settings("T01", c=k) for k in design.SCRATCH})
    configs = {f"screen-{k}-f{a['fold']}": v for k, v in settings.items()}
    if job.name not in configs or Path(a["output"]).parts[-2:] != (job.name, trial.name):
        raise ValueError("Wrong screen identity")
    horizon = design.horizon(contract["selected"], False, "short")
    expected = dict(
        **configs[job.name], **horizon, seed=design.SEEDS[0], parent=None, parent_sha256=None
    )
    if (
        any(a[k] != v for k, v in expected.items())
        or any(a[k] != r[k] for k in ("arch", "seed", "features"))
        or r["steps"] != horizon["steps"]
    ):
        raise ValueError("Wrong screen configuration")
    events = [json.loads(line) for line in (trial / "validation.jsonl").read_text().splitlines()]
    steps = list(range(horizon["eval_every"], r["steps"], horizon["eval_every"])) + [r["steps"]]
    if [v["step"] for v in events] != steps or r["evaluations"] != len(events):
        raise ValueError("Incomplete screen")
    for event in events:
        m = event["metrics"]
        c = m["counts"]
        if (
            c.keys() != COUNTS
            or any(type(v) is not int or v < 0 for v in c.values())
            or signals.rates(c) != m
        ):
            raise ValueError("Invalid validation counters")
    best = max(events, key=lambda v: v["metrics"]["score"])
    if r["best_step"] != best["step"] or r["best_metrics"] != best["metrics"]:
        raise ValueError("Wrong selected checkpoint")


def panel(data, job):
    methods.verify(data / "SHA256SUMS", RELEASE)
    for line in (data / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        if name in campaign.CODE:
            methods.verify(campaign.HERE / name, digest)
        if name in ("campaign.json", "train.jsonl", "manifest.json"):
            methods.verify(data / name, digest)
    seal = campaign.load(job / "verified.json")
    if seal["release"] != RELEASE or type(seal["attempt"]) is not int or seal["attempt"] < 1:
        raise ValueError("Invalid trial seal")
    trial = job / f"trial-{seal['attempt']}"
    methods.verify(trial / "receipt.json", seal["receipt_sha256"])
    r = campaign.load(trial / "receipt.json")
    a = r["args"]
    fold = a["fold"]
    if (
        r["status"] != "complete"
        or r["command"] != "train"
        or r["sources"] != adaptive.sources()
        or r["input"]["sha256"] != campaign.TRAIN
        or fold not in (0, 1, 2)
        or a["eval_limit"] != 768
        or a["eval_batch"] != 4
        or a["mix"] != "complete"
    ):
        raise ValueError("Expected a complete short training-fold screen")
    for name in ("steps", "validation"):
        methods.verify(trial / (name + ".jsonl"), r[name + "_sha256"])
    cfg = campaign.load(data / "campaign.json")
    contract = cfg["inputs"][f"{fold}/complete/768"]
    if any(r["input"][k] != v for k, v in contract.items()):
        raise ValueError("Wrong screen cohort")
    check_configuration(job, trial, r, contract)
    held = []
    with (data / "train.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["split"] != "train":
                raise ValueError("Expected training records only")
            if row["fold"] == fold and row["supervision"] == "complete":
                held.append(row)
    docs = adaptive.subset(held, 768)
    ids = [row["id"] for row in docs]
    if len(set(ids)) != 768 or adaptive.digest(ids) != contract["validation_id_sha256"]:
        raise ValueError("Wrong panel membership or order")
    return trial, r, docs


@torch.inference_mode()
def predict(data, trial, r, docs, trace):
    weights = trial / "weights.safetensors"
    methods.verify(weights, r["weights_sha256"])
    path = None if r["arch"] == "scratch" else data / "encoder"
    model, tok = signals.build(r["arch"], path, r["seed"], "cpu", r["features"])
    model.load_state_dict(load_file(weights))
    if methods.parameter_hash(model) != r["final"]:
        raise ValueError("Wrong checkpoint parameters")
    model.eval()
    with trace.open("x", encoding="utf-8") as f:
        for i in range(0, len(docs), 4):
            group = docs[i : i + 4]
            inputs, _, _ = signals.batch(group, tok, "cpu", r["features"])
            logits = model(*inputs)
            if logits.shape[:2] != inputs[1].shape or not torch.isfinite(logits).all():
                raise ValueError("Invalid CPU inference")
            for row, tokens in zip(group, logits.argmax(-1).tolist(), strict=True):
                spans = methods.decode(tokens[: len(row["text"])])
                print(json.dumps(dict(id=row["id"], spans=spans)), file=f)
    return dict(device="cpu", torch=str(torch.__version__), threads=torch.get_num_threads())


def summarize(trial, r, docs, trace, receipt):
    if __package__:
        from . import score
    else:
        import score

    meta = campaign.load(receipt)
    methods.verify(trace, meta["trace_sha256"])
    methods.verify(trial / "receipt.json", meta["receipt_sha256"])
    methods.verify(Path(__file__), meta["script_sha256"])
    if (
        meta["weights_sha256"] != r["weights_sha256"]
        or meta["validation_id_sha256"] != r["input"]["validation_id_sha256"]
        or meta["device"] != "cpu"
        or meta["documents"] != len(docs)
    ):
        raise ValueError("Mismatched CPU replay")
    gold = {row["id"]: row for row in docs}
    summary, _, scores = score.measure(gold, trace)
    counts = Counter()
    for item in scores.values():
        counts.update(item)
    differences = {
        key: dict(cpu=counts[key], gpu=value)
        for key, value in r["best_metrics"]["counts"].items()
        if counts[key] != value
    }
    return dict(
        summary,
        total=score.summary(counts),
        monitor_differences=differences,
        score_sha256=methods.sha(Path(score.__file__)),
        replay_sha256=methods.sha(receipt),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("predict", "summarize"))
    for name in ("release", "job", "trace", "receipt"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    trial, r, docs = panel(args.release, args.job)
    if args.action == "predict":
        if args.receipt.exists():
            parser.error("Choose a fresh receipt path")
        result = predict(args.release, trial, r, docs, args.trace)
        result.update(
            receipt_sha256=methods.sha(trial / "receipt.json"),
            trace_sha256=methods.sha(args.trace),
            validation_id_sha256=r["input"]["validation_id_sha256"],
            weights_sha256=r["weights_sha256"],
            script_sha256=methods.sha(Path(__file__)),
            documents=len(docs),
        )
        with args.receipt.open("x", encoding="utf-8") as f:
            print(json.dumps(result, indent=2), file=f)
    else:
        result = summarize(trial, r, docs, args.trace, args.receipt)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
