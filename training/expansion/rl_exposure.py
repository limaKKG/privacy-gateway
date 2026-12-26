import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

if __package__:
    from . import adaptive, campaign, design, methods, partitions
else:
    import adaptive
    import campaign
    import design
    import methods
    import partitions

RELEASE = "6d6858602f2cc86bfc14a196791657f691631bc1fa9b19caa2439d626fa3392d"


def describe(rows):
    counts = [sum(x["label"] == "SECRET" for x in r["spans"]) for r in rows]
    pairs = Counter(r["pair_id"] for r in rows if r["pair_id"])
    challenges = [r for r in rows if r["source"] == "challenge"]
    cells = Counter(map(partitions.cell, challenges))
    return dict(
        documents=len(rows),
        unique=len({r["id"] for r in rows}),
        groups=len({r["group_id"] for r in rows}),
        pairs_both=sum(n == 2 for n in pairs.values()),
        pairs_one=sum(n == 1 for n in pairs.values()),
        clean=sum(not r["spans"] for r in rows),
        secret_documents=sum(n > 0 for n in counts),
        secret_spans=sum(counts),
        multi_secret=sum(n > 1 for n in counts),
        sources=dict(Counter(r["source"] for r in rows)),
        language=dict(Counter(r["language"] for r in rows)),
        code_languages=len({r["code_language"] for r in rows} - {"none"}),
        challenge_families=len({r["family"] for r in challenges}),
        challenge_cells=len(cells),
        cell_min=min(cells.values(), default=0),
        cell_max=max(cells.values(), default=0),
    )


def order(rows, seed, steps):
    return methods.batches(rows, SimpleNamespace(seed=seed, steps=steps, batch=design.BATCH))


def observed(jobs, cfg, complete):
    if campaign.load(jobs / "release.json")["sha256"] != RELEASE:
        raise ValueError("Wrong jobs release")
    summaries = {}
    for seal in sorted(jobs.glob("*/verified.json")):
        name = seal.parent.name
        meta = campaign.load(seal)
        trial = seal.parent / f"trial-{meta['attempt']}"
        methods.verify(trial / "receipt.json", meta["receipt_sha256"])
        r = campaign.load(trial / "receipt.json")
        a = r["args"]
        if not a["objective"].startswith("rl-"):
            continue
        fold = a["fold"]
        cohort = cfg["inputs"][f"{fold}/complete/{a['eval_limit']}"]
        if (
            meta["release"] != RELEASE
            or r["status"] != "complete"
            or r["input"]["sha256"] != campaign.TRAIN
            or a["objective"] not in {"rl-coverage", "rl-boundary", "rl-hybrid"}
            or a["seed"] not in design.SEEDS
            or a["draws"] not in {4, 8}
            or a["batch"] != design.BATCH
            or a["mix"] != "complete"
            or r["sources"] != adaptive.sources()
            or any(r["input"][k] != v for k, v in cohort.items())
            or not 1 <= r["best_step"] <= r["steps"] <= a["steps"]
        ):
            raise ValueError("Unexpected policy receipt")
        steps = trial / "steps.jsonl"
        methods.verify(steps, r["steps_sha256"])
        fit = [x for x in complete if x["fold"] != fold]
        seen = []
        digest = hashlib.sha256()
        variable = lo = hi = 0
        result = dict(fold=fold, objective=a["objective"], draws=a["draws"], seed=a["seed"])
        with steps.open() as stream:
            for i, (line, batch) in enumerate(
                zip(stream, order(fit, a["seed"], r["steps"]), strict=True), 1
            ):
                row = json.loads(line)
                ids = [x["id"] for x in batch]
                n = row["variable_groups"]
                if (
                    row["step"] != i
                    or row["ids"] != ids
                    or not 0 <= n <= len(ids)
                    or int(n) != n
                    or row["sampled_actions"] != len(ids) * a["draws"]
                ):
                    raise ValueError("Invalid training trace")
                digest.update((adaptive.digest(ids) + "\n").encode())
                seen.extend(batch)
                variable += int(n)
                positives = sum(any(t["label"] == "SECRET" for t in x["spans"]) for x in batch)
                lo += max(0, int(n) - (len(ids) - positives))
                hi += min(positives, int(n))
                for prefix in ("best_", ""):
                    if i != r["best_step" if prefix else "steps"]:
                        continue
                    stats = describe(seen)
                    stats.update(variable_groups=variable, sampled_actions=len(seen) * a["draws"])
                    exposure = r[prefix + "exposure"]
                    if (
                        any(
                            stats[k] != exposure[k]
                            for k in ("unique", "documents", "variable_groups", "sampled_actions")
                        )
                        or stats["groups"] != exposure["unique_groups"]
                        or digest.hexdigest() != r[prefix + "order_sha256"]
                    ):
                        raise ValueError("Exposure discrepancy")
                    stats.update(
                        steps=i,
                        varying_fraction=variable / len(seen),
                        varying_secret_document_bounds=[lo, hi],
                    )
                    result["selected" if prefix else "executed"] = stats
        summaries[name] = result
    return summaries


def measure(release, jobs):
    methods.verify(release / "SHA256SUMS", RELEASE)
    for line in (release / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        if name in campaign.CODE:
            methods.verify(Path(__file__).with_name(name), digest)
        if name in ("campaign.json", "train.jsonl", "manifest.json"):
            methods.verify(release / name, digest)
    cfg = campaign.load(release / "campaign.json")
    if cfg["train_sha256"] != campaign.TRAIN or cfg["design"] != json.loads(
        json.dumps(design.specification())
    ):
        raise ValueError("Changed protocol")
    with (release / "train.jsonl").open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    if len(rows) != cfg["rows"] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Wrong training count")
    units = {}
    for r in rows:
        if r["split"] != "train" or r["fold"] not in design.FOLDS:
            raise ValueError("Unexpected split")
        for field in ("group_id", "family", "pair_id"):
            key = r.get(field)
            if key and units.setdefault((field, key), r["fold"]) != r["fold"]:
                raise ValueError("Cross-fold lineage")
    full = [r for r in rows if r["supervision"] == "complete"]
    seed = design.SEEDS[0]
    result = dict(
        release=RELEASE,
        training_sha256=campaign.TRAIN,
        seed=seed,
        batch=design.BATCH,
        all_training_rows=len(rows),
        excluded_positive_only=len(rows) - len(full),
        complete=describe(full),
        per_source={
            k: describe([x for x in full if x["source"] == k])
            for k in sorted({x["source"] for x in full})
        },
        planned={},
    )
    for fold in design.FOLDS:
        fit = [r for r in full if r["fold"] != fold]
        held = [r for r in full if r["fold"] == fold]
        levels = {}
        for level in ("short", "medium", "full"):
            horizon = design.horizon(len(fit), True, level)
            steps = horizon["steps"]
            limit = horizon["eval_limit"]
            panel = adaptive.subset(held, limit)
            contract = cfg["inputs"][f"{fold}/complete/{limit}"]
            for seq, key in ((fit, "fit_id_sha256"), (panel, "validation_id_sha256")):
                if adaptive.digest([r["id"] for r in seq]) != contract[key]:
                    raise ValueError("Wrong cohort")
            prefix = [r for batch in order(fit, seed, steps) for r in batch]
            levels[level] = dict(
                max_steps=steps, train_at_cap=describe(prefix), validation=describe(panel)
            )
        result["planned"][str(fold)] = levels
    if jobs:
        result["verified_sampled_jobs"] = observed(jobs, cfg, full)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--release", type=Path, required=True)
    cli.add_argument("--jobs", type=Path)
    args = cli.parse_args()
    print(
        json.dumps(measure(args.release, args.jobs), ensure_ascii=False, indent=2, sort_keys=True)
    )
