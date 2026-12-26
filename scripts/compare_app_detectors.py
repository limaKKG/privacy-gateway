import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from privacy_gateway.detection import MMbertDetector
from privacy_gateway.research.baselines import ProductAdapter
from privacy_gateway.research.metrics import (
    evaluate_scoped_predictions,
    file_sha256,
    paired_cluster_bootstrap,
    read_jsonl,
)


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def mask(row):
    return {i for span in row["native_spans"] for i in range(span["start"], span["end"])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mmbert", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    panel = Path("data/research-v2/extraction/subsets/balanced-dev.jsonl.gz")
    gold = read_jsonl(panel)
    if len(gold) != 300 or any(row["split"] != "dev" for row in gold):
        raise ValueError("unexpected dev panel")
    pin = json.loads(Path("baselines/model-lock.json").read_text())["models"]["product"]
    product = ProductAdapter("product", Path("models/gliner-pii"), pin, "cpu", 2)
    modes = {"default": None, "additional": MMbertDetector(args.mmbert)}
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    results = {name: [] for name in modes}
    summary = {
        "source": {
            str(p): file_sha256(p)
            for p in [
                panel,
                Path(__file__),
                Path("src/privacy_gateway/detection.py"),
                Path("src/privacy_gateway/research/encoder.py"),
                Path("src/privacy_gateway/research/baselines.py"),
                Path("src/privacy_gateway/research/metrics.py"),
                args.mmbert / "checkpoint-manifest.json",
            ]
        },
        "product": product.metadata,
        "threads": 2,
        "lost_mask_documents": 0,
    }
    for i, row in enumerate(gold[:2] + gold):
        for name in list(modes)[:: 1 if i % 2 == 0 else -1]:
            product.engine.supplementary = modes[name]
            start = time.perf_counter_ns()
            try:
                result = product.predict(row["text"], {})
            except Exception as exc:
                result = dict(spans=[], native_spans=[], parse_error=type(exc).__name__)
            elapsed = (time.perf_counter_ns() - start) / 1e6
            if i >= 2:
                pred = dict(id=row["id"], latency_ms=elapsed, **result)
                results[name].append(pred)
                with (out / (name + ".jsonl")).open("a") as f:
                    print(json.dumps(pred, ensure_ascii=False), file=f)
        if i >= 2:
            summary["lost_mask_documents"] += bool(
                mask(results["default"][-1]) - mask(results["additional"][-1])
            )
        if i % 50 == 1:
            print(i - 1, flush=True)
    for scope in ("full", "shared", "native"):
        paired = []
        for name, rows in results.items():
            report, docs = evaluate_scoped_predictions(gold, rows, scope=scope)
            paired.append(docs)
            save(out / f"{name}.{scope}.json", report)
            if scope == "full":
                summary[name] = dict(
                    overall=report["overall"],
                    secret_misses=report["by_label"]["SECRET"]["counts"][
                        "documents_with_uncovered_gold"
                    ],
                    p95_ms=sorted(r["latency_ms"] for r in rows)[284],
                )
        save(out / f"{scope}.paired.json", paired_cluster_bootstrap(*paired))
    save(out / "summary.json", summary)


if __name__ == "__main__":
    main()
