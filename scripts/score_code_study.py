import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from privacy_gateway.research import metrics


def effective_mask(row, pred):
    text = row["text"]
    mask = bytearray(len(text))
    if pred.get("parse_error"):
        return mask
    for span in pred.get("native_spans", pred.get("spans", [])):
        label = span.get("label") if isinstance(span, dict) else None
        parsed, error = metrics._span(
            span, text, {label} if isinstance(label, str) and label else set()
        )
        if not error:
            start, end, _ = parsed
            mask[start:end] = bytes([1]) * (end - start)
    return mask


def twins(pair_id, members, gold, masks):
    if len(members) != 2 or not all(
        members[0][key] == members[1][key]
        for key in ("language", "role", "group_id", "scenario_family", "source")
    ):
        raise ValueError(f"{pair_id}: expected two related messages")
    private, public = sorted(members, key=lambda d: len(gold[d["id"]]["spans"]), reverse=True)
    operational = gold[private["id"]]
    example = gold[public["id"]]

    def surfaces(row, secret):
        return Counter(
            row["text"][s["start"] : s["end"]]
            for s in row["spans"]
            if (s["label"] == "SECRET") == secret
        )

    targets = surfaces(operational, False)
    if (
        not targets
        or surfaces(example, False)
        or surfaces(operational, True) != surfaces(example, True)
    ):
        raise ValueError(f"{pair_id}: inconsistent credential or context labels")
    keep = True
    for value, count in targets.items():
        matches = list(re.finditer(re.escape(value), example["text"]))
        if len(matches) != count:
            raise ValueError(f"{pair_id}: twin occurrence mismatch")
        if any(any(masks[public["id"]][m.start() : m.end()]) for m in matches):
            keep = False
    valid = all(not doc["counts"]["format_failure_documents"] for doc in members)
    covered = all(not doc["counts"]["documents_with_uncovered_gold"] for doc in members)
    private["counts"].update(
        pairs=1,
        successful_pairs=int(valid and covered and keep),
        pairs_with_public_overlap=int(not keep),
        pairs_with_failure=int(not valid),
    )
    for doc in members:
        doc["pair_success"] = valid and covered and keep
        doc["pair_public_overlap"] = not keep


EXTRA = (
    "secret_documents",
    "secret_missed_documents",
    "pairs",
    "successful_pairs",
    "pairs_with_public_overlap",
    "pairs_with_failure",
)
RATES = {
    "secret_document_miss_rate": ("secret_missed_documents", "secret_documents"),
    "pair_success_rate": ("successful_pairs", "pairs"),
}


def summary(docs):
    totals = Counter()
    for doc in docs:
        totals.update(doc["counts"])
    data = metrics.summarize(totals)
    data["counts"].update({key: totals[key] for key in EXTRA})
    for key, (n, d) in RATES.items():
        data["metrics"][key] = totals[n] / totals[d] if totals[d] else None
    return data


def score(gold_rows, predictions):
    gold = metrics._index(gold_rows, "gold")
    indexed = metrics._index(predictions, "prediction")
    if gold.keys() != indexed.keys():
        raise ValueError(
            f"Prediction ID mismatch: {len(gold.keys() - indexed.keys())} missing, {len(indexed.keys() - gold.keys())} extra"
        )
    prepared = []
    for p in predictions:
        p = p.copy()
        if "native_spans" in p:
            p.setdefault("spans", [])
        if p.get("inference_executed") is False and not p.get("parse_error"):
            p["parse_error"] = "inference_not_executed"
        prepared.append(p)
    native, docs = metrics.evaluate_scoped_predictions(gold_rows, prepared, scope="native")
    masks = {p["id"]: effective_mask(gold[p["id"]], p) for p in prepared}
    pairs = defaultdict(list)
    for doc in docs:
        key = doc["id"]
        row = gold[key]
        for field in ("pair_id", "role", "scenario_family", "language", "group_id"):
            if not isinstance(row.get(field), str) or not row[field]:
                raise ValueError(f"{key}: missing {field}")
            doc[field] = row[field]
        secrets = [s for s in row["spans"] if s["label"] == "SECRET"]
        missed = any(not all(masks[key][s["start"] : s["end"]]) for s in secrets)
        doc["counts"].update(
            secret_documents=int(bool(secrets)), secret_missed_documents=int(missed)
        )
        if sum(masks[key]) != doc["counts"]["predicted_chars"]:
            raise ValueError(f"{key}: native mask disagreement")
        pairs[row["pair_id"]].append(doc)
    for pair, members in pairs.items():
        twins(pair, members, gold, masks)
    report = dict(
        overall=summary(docs), latency_ms=native["latency_ms"], scope=native["comparison_scope"]
    )
    for field in ("language", "role", "scenario_family"):
        report["by_" + field] = {
            v: summary(d for d in docs if d[field] == v) for v in sorted({d[field] for d in docs})
        }
    return report, docs


def compare(left, right, baseline, candidate):
    if len({d["source"] for d in left}) != 1:
        raise ValueError("Code study expects a single source")
    comparison = metrics.paired_cluster_bootstrap(left, right, cluster_keys=("scenario_family",))
    groups = sorted(baseline["by_scenario_family"])
    for key, (n, d) in RATES.items():
        a, b = [report["overall"]["metrics"][key] for report in (baseline, candidate)]
        rng = random.Random(comparison["seed"])
        values = []
        if comparison["status"] == "ok":
            for _ in range(comparison["replicates"]):
                draw = [rng.choice(groups) for _ in groups]
                rows = [baseline["by_scenario_family"][v]["counts"] for v in draw]
                denom = sum(row[d] for row in rows)
                if denom:
                    values.append(
                        sum(
                            candidate["by_scenario_family"][v]["counts"][n]
                            - baseline["by_scenario_family"][v]["counts"][n]
                            for v in draw
                        )
                        / denom
                    )
        comparison["contrasts"][key] = dict(
            baseline=a,
            candidate=b,
            candidate_minus_baseline=b - a if None not in (a, b) else None,
            ci95=[metrics.percentile(values, p) for p in (0.025, 0.975)] if values else None,
            defined_replicates=len(values),
            undefined_replicates=comparison["replicates"] - len(values)
            if comparison["status"] == "ok"
            else None,
        )
    return comparison


def main():
    parser = argparse.ArgumentParser()
    for arg in ("gold", "predictions", "output", "baseline"):
        parser.add_argument("--" + arg, type=Path, required=arg != "baseline")
    args = parser.parse_args()
    gold = metrics.read_jsonl(args.gold)
    candidate, docs = score(gold, metrics.read_jsonl(args.predictions))
    inputs = {
        k: dict(path=str(v), sha256=metrics.file_sha256(v))
        for k, v in (
            ("gold", args.gold),
            ("predictions", args.predictions),
            ("baseline", args.baseline),
            ("scorer", Path(__file__)),
            ("metrics", Path(metrics.__file__)),
        )
        if v
    }
    result = dict(inputs=inputs, candidate=candidate)
    if args.baseline:
        baseline, base_docs = score(gold, metrics.read_jsonl(args.baseline))
        result.update(
            baseline=baseline, paired_comparison=compare(base_docs, docs, baseline, candidate)
        )
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    with (args.output / "documents.jsonl").open("x") as stream:
        for doc in docs:
            print(json.dumps(doc, ensure_ascii=False, allow_nan=False), file=stream)
    print(json.dumps(candidate["overall"], indent=2))


if __name__ == "__main__":
    main()
