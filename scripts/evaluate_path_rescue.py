import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from privacy_gateway.research.metrics import (
    evaluate_scoped_predictions,
    file_sha256,
    paired_cluster_bootstrap,
    read_jsonl,
)
from privacy_gateway.research.path_rescue import MODES, PATH, private_paths, rescue


def detector(rows):
    return [
        dict(
            id=row["id"],
            spans=[dict(start=a, end=b, label=PATH) for a, b in private_paths(row["text"])],
        )
        for row in rows
    ]


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    base = Path("data/research-v2/extraction")
    inputs = [
        args.predictions,
        base / "subsets/balanced-dev.jsonl.gz",
        base / "canonical/train.jsonl.gz",
    ]
    predictions, gold, train = map(read_jsonl, inputs)
    if not all(row["split"] == "train" for row in train) or not all(
        row["split"] == "dev" for row in gold
    ):
        raise ValueError("unexpected splits")
    texts = {row["id"]: row["text"] for row in gold}
    path_ids = {row["id"] for row in gold if any(s["label"] == PATH for s in row["spans"])}
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    summary = {
        "sha256": {
            str(p): file_sha256(p)
            for p in inputs + [Path(__file__), Path("src/privacy_gateway/research/path_rescue.py")]
        }
    }
    _, original = evaluate_scoped_predictions(gold, predictions)
    for mode in ("original", "paths_only", *MODES, "strict"):
        timings = []
        if mode == "original":
            rows = predictions
        elif mode == "paths_only":
            rows = detector(gold)
        else:
            rows = []
            for prediction in predictions:
                start = time.perf_counter_ns()
                variant = "combined" if mode == "strict" else mode
                row = rescue(texts[prediction["id"]], prediction, variant)
                if mode == "strict":
                    row["rescue_mode"] = mode
                    if row.get("unresolved_items"):
                        row.update(spans=[], parse_error="unresolved_item")
                rows.append(row)
                timings.append((time.perf_counter_ns() - start) / 1000)
        with (output / (mode + ".jsonl")).open("x") as f:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=f)
        stats = summary[mode] = {}
        if timings:
            stats["cpu_p95_us"] = sorted(timings)[int(len(timings) * 0.95) - 1]
            stats["partial_documents"] = sum(bool(r.get("unresolved_items")) for r in rows)
        for scope in ("full", "shared", "native"):
            report, documents = evaluate_scoped_predictions(gold, rows, scope=scope)
            save(output / (mode + "." + scope + ".json"), report)
            counts = report["overall"]["counts"]
            stats[scope] = dict(
                f1=report["overall"]["metrics"]["exact_f1"],
                misses=counts["documents_with_uncovered_gold"],
                extra_chars=counts["extra_masked_chars"],
                failures=counts["parse_failures"],
            )
            if scope == "full":
                stats["path_tp"] = report["by_label"][PATH]["counts"]["exact_tp"]
                stats["secret_misses"] = report["by_label"]["SECRET"]["counts"][
                    "documents_with_uncovered_gold"
                ]
                stats["path_document_misses"] = sum(
                    doc["counts"]["documents_with_uncovered_gold"]
                    for doc in documents
                    if doc["id"] in path_ids
                )
                stats["other_document_misses"] = (
                    stats[scope]["misses"] - stats["path_document_misses"]
                )
                if mode in {"combined", "strict"}:
                    name = "paired.json" if mode == "combined" else "strict-paired.json"
                    save(output / name, paired_cluster_bootstrap(original, documents))
        print(mode, stats, flush=True)
    sources = {}
    for source in sorted({s["source"] for s in train}):
        rows = [s for s in train if s["source"] == source]
        report, _ = evaluate_scoped_predictions(rows, detector(rows))
        negative = [s for s in rows if not any(t["label"] == PATH for t in s["spans"])]
        sources[source] = dict(
            documents=len(rows),
            negatives=len(negative),
            false_positive_docs=sum(bool(s["spans"]) for s in detector(negative)),
            counts=report["by_label"][PATH]["counts"],
        )
    print(sources)
    summary["train_paths_only"] = sources
    save(output / "summary.json", summary)


if __name__ == "__main__":
    main()
