import argparse
import json
import sys
from collections import Counter
from pathlib import Path

if __package__:
    from . import adaptive, campaign, methods, score, signals
else:
    import adaptive
    import campaign
    import methods
    import score
    import signals

ROOT = Path(__file__).resolve().parents[2]


def control(data):
    sys.path.insert(0, str(ROOT / "src"))
    from privacy_gateway.research.baselines import create_adapter

    contract = campaign.contract(data)
    if contract != campaign.load(ROOT / "research/expansion/campaign.json"):
        raise ValueError("Unexpected training release")
    rules = create_adapter("rules", None, device="cpu", threads=2)
    panels = [[] for _ in range(3)]
    for row in score.read(data / "train.jsonl"):
        if row["split"] != "train":
            raise ValueError("Only training folds may enter the audit")
        if row["supervision"] == "complete":
            panels[row["fold"]].append(row)
    methods.verify(data / "train.jsonl", campaign.TRAIN)
    result = []
    seen = set()
    for fold, panel in enumerate(panels):
        rows = adaptive.subset(panel, 768)
        ids = [r["id"] for r in rows]
        expected = contract["inputs"][f"{fold}/complete/768"]
        digest = adaptive.digest(ids)
        if (
            len(set(ids)) != 768
            or seen.intersection(ids)
            or digest != expected["validation_id_sha256"]
        ):
            raise ValueError("Mismatched or repeated validation cohort")
        seen.update(ids)
        counts = Counter()
        for row in rows:
            native = rules.predict(row["text"], {})
            event = score.event(row, native)
            if event["invalid"]:
                raise ValueError("Invalid rule output")
            counts.update(event)
        metrics = signals.rates(counts)
        result.append(dict(fold=fold, validation_id_sha256=digest, metrics=metrics))
    return dict(
        control="rules",
        adapter=rules.metadata,
        source_sha256=methods.sha(Path(__file__)),
        training_sha256=campaign.TRAIN,
        panels=result,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    evidence = control(args.data)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(evidence, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
