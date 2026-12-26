"""Evaluate recorded span predictions without loading a model or modifying the data."""

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from privacy_gateway.research.metrics import (  # noqa: E402
    evaluate_scoped_predictions,
    file_sha256,
    paired_cluster_bootstrap,
    plot_output_paths,
    read_jsonl,
    validate_output_paths,
    write_plots,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True, help="Candidate JSONL[.gz]")
    parser.add_argument("--baseline", type=Path, help="Optional paired baseline JSONL[.gz]")
    parser.add_argument("--output", type=Path, required=True, help="Summary JSON")
    parser.add_argument("--per-document", type=Path, help="JSONL or CSV; default beside summary")
    parser.add_argument("--plots-dir", type=Path, help="Optional matplotlib SVG/PDF/PNG and plot-data JSON directory")
    parser.add_argument("--labels", help="Comma-separated ontology override; exact labels only")
    parser.add_argument("--scope", choices=("full", "shared", "native"), default="full")
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    labels = args.labels.split(",") if args.labels else None
    try:
        output_docs = args.per_document or args.output.with_suffix(".documents.jsonl")
        if output_docs.suffix not in (".jsonl", ".csv"):
            raise ValueError("--per-document must end in .jsonl or .csv")
        paths = [args.output, output_docs]
        if args.plots_dir:
            paths.extend(plot_output_paths(args.plots_dir))
        validate_output_paths(paths, (path for path in
                                     (args.gold, args.predictions, args.baseline) if path))
        gold = read_jsonl(args.gold)
        candidate, candidate_docs = evaluate_scoped_predictions(
            gold, read_jsonl(args.predictions), scope=args.scope, labels=labels)
        reports, docs = {"candidate": candidate}, {"candidate": candidate_docs}
        result = {"schema_version": 1, "inputs": {
            "gold": {"path": str(args.gold), "sha256": file_sha256(args.gold)},
            "candidate": {"path": str(args.predictions), "sha256": file_sha256(args.predictions)},
        }, "reports": reports}
        if args.baseline:
            baseline, baseline_docs = evaluate_scoped_predictions(
                gold, read_jsonl(args.baseline), scope=args.scope, labels=labels)
            reports["baseline"], docs["baseline"] = baseline, baseline_docs
            result["inputs"]["baseline"] = {"path": str(args.baseline),
                                             "sha256": file_sha256(args.baseline)}
            result["paired_comparison"] = paired_cluster_bootstrap(
                baseline_docs, candidate_docs, replicates=args.bootstrap_replicates, seed=args.seed)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        output_docs.parent.mkdir(parents=True, exist_ok=True)
        records = [{"model": model, **row} for model, rows in docs.items() for row in rows]
        with output_docs.open("x", encoding="utf-8", newline="") as destination:
            if output_docs.suffix == ".csv":
                flat = [{key: value for key, value in row.items() if key not in ("counts", "metrics")}
                        | row["counts"] | row["metrics"] for row in records]
                for row in flat:
                    row["span_errors"] = json.dumps(row["span_errors"], ensure_ascii=False)
                    row["annotated_labels"] = json.dumps(row["annotated_labels"], ensure_ascii=False)
                writer = csv.DictWriter(destination, fieldnames=list(flat[0]))
                writer.writeheader()
                writer.writerows(flat)
            else:
                for row in records:
                    destination.write(json.dumps(row, ensure_ascii=False, sort_keys=True,
                                                 allow_nan=False) + "\n")
        result["per_document"] = str(output_docs)
        result["figures"] = write_plots(args.plots_dir, reports) if args.plots_dir else []
        with args.output.open("x", encoding="utf-8") as destination:
            destination.write(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True,
                                         allow_nan=False) + "\n")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps({"output": str(args.output), "per_document": str(output_docs),
                      "documents": len(gold), "figures": result["figures"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
