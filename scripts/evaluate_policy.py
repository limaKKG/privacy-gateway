import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as target:
        for row in rows:
            target.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")


def require_policy_rows(rows):
    from privacy_gateway.research.rewards import validate_spans

    for row in rows:
        if (row.get("task_type") != "candidate_policy"
                or row.get("representation") != "candidate_policy"
                or not isinstance(row.get("required_mask_spans"), list)
                or not isinstance(row.get("entity_spans"), list)):
            raise ValueError("policy evaluation requires explicit candidate_policy rows with required_mask_spans and entity_spans")
        canonical = validate_spans(row["text"], [{k: s[k] for k in ("start", "end", "label")} for s in row["spans"]])
        private = validate_spans(row["text"], [{k: s[k] for k in ("start", "end", "label")} for s in row["required_mask_spans"]])
        if set(canonical) != set(private):
            raise ValueError("policy canonical spans must equal required-mask annotations")


def prepare(args):
    from privacy_gateway.research.metrics import (
        evaluate_predictions,
        file_sha256,
        read_jsonl,
        validate_output_paths,
    )
    from privacy_gateway.research.policy import make_candidates

    validate_output_paths([args.output], [args.gold, args.proposals, args.proposer_receipt])
    gold, proposals = read_jsonl(args.gold), read_jsonl(args.proposals)
    require_policy_rows(gold)
    _, audit = evaluate_predictions(gold, proposals)
    invalid = {row["id"]: row["span_errors"] for row in audit if row["span_errors"]}
    provenance = json.loads(args.proposer_receipt.read_text())
    if (provenance.get("uses_gold") is not False
            or provenance.get("predictions_sha256") != file_sha256(args.proposals)
            or not isinstance(provenance.get("model_revision"), str)
            or not provenance["model_revision"]
            or not isinstance(provenance.get("settings"), dict)
            or not provenance.get("name")):
        raise ValueError("blind proposer receipt must bind prediction hash, name, revision, settings and uses_gold=false")
    indexed = {row["id"]: row for row in proposals}
    result, failures = [], 0
    for row in gold:
        prediction = indexed[row["id"]]
        error = prediction.get("parse_error")
        if row["id"] in invalid:
            error = "invalid proposer spans: " + json.dumps(invalid[row["id"]], sort_keys=True)
        candidates = []
        if not error:
            try:
                candidates = make_candidates(row["text"], prediction["spans"],
                                             origin="frozen_proposer", proposer=provenance)
            except (ValueError, KeyError, TypeError) as exc:
                error = str(exc)
        failures += bool(error)
        if args.candidate_order_seed is not None:
            random.Random(f"{args.candidate_order_seed}:{row['id']}").shuffle(candidates)
            candidates = [dict(candidate, id=f"c{i}") for i, candidate in enumerate(candidates)]
        result.append(dict(row, candidates=candidates, candidate_origin="frozen_proposer",
                           proposer=provenance, proposer_error=error or None,
                           candidate_order_seed=args.candidate_order_seed,
                           task_type="candidate_policy", representation="candidate_policy"))
    write_rows(args.output, result)
    return {"output": str(args.output), "rows": len(result), "proposer_failures": failures,
            "sha256": file_sha256(args.output), "candidate_sources": "prediction spans only; no oracle fallback"}


def score(args):
    from privacy_gateway.research.metrics import (
        file_sha256,
        latency_summary,
        read_jsonl,
        validate_output_paths,
    )
    from privacy_gateway.research.policy import evaluate_policy_rows

    validate_output_paths([args.output], [args.gold, args.predictions])
    gold, predictions = read_jsonl(args.gold), read_jsonl(args.predictions)
    require_policy_rows(gold)
    inputs = {row["id"]: row for row in gold}
    normalized = []
    for row in predictions:
        error = row.get("parse_error")
        if error is not None and not isinstance(error, (str, bool)):
            raise ValueError("classifier parse_error must be string, boolean or null")
        if row.get("blocked") is True and not error:
            error = "classifier reported blocked"
        if row["id"] in inputs and inputs[row["id"]].get("proposer_error"):
            error = inputs[row["id"]]["proposer_error"]
        normalized.append(dict(row, completion=None, parse_error=error) if error else row)
    result = evaluate_policy_rows(gold, normalized, require_blind=not args.oracle_diagnostic)
    result["schema_version"] = 2
    result["scope"] = "oracle-candidate diagnostic" if args.oracle_diagnostic else "blind-proposal end-to-end policy"
    result["inputs"] = {"gold_sha256": file_sha256(args.gold),
                        "predictions_sha256": file_sha256(args.predictions)}
    result["selection_authorized"] = False
    result["selection_note"] = "This scoring command does not establish human annotation approval or select/promote a model."
    result["proposer_failure_documents"] = sum(bool(row.get("proposer_error")) for row in gold)
    result["proposer_failure_handling"] = "force BLOCK regardless of a classifier response; retain document and utility loss"
    result["by_language"], result["by_source"] = {}, {}
    indexed = {row["id"]: row for row in normalized}
    for field in ("language", "source"):
        groups = defaultdict(list)
        for row in gold:
            if not isinstance(row.get(field), str) or not row[field]:
                raise ValueError(f"policy gold requires nonempty {field}")
            groups[row[field]].append(row)
        for key, rows in sorted(groups.items()):
            report = evaluate_policy_rows(rows, [indexed[row["id"]] for row in rows],
                                          require_blind=not args.oracle_diagnostic)
            result["by_" + field][key] = {"counts": report["counts"], "metrics": report["metrics"]}
    macro = {}
    for key in result["metrics"]:
        values = [result["by_language"].get(language, {}).get("metrics", {}).get(key)
                  for language in ("en", "ru", "mixed")]
        macro[key] = sum(values) / 3 if all(value is not None for value in values) else None
    result["macro_language"] = {"languages": ["en", "ru", "mixed"], "metrics": macro}
    times = [row["latency_ms"] for row in predictions if row.get("latency_ms") is not None]
    if any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in times):
        raise ValueError("latency must be finite and nonnegative")
    result["classifier_latency_ms"] = latency_summary(times, len(predictions))
    result["latency_note"] = "Classifier input timings only; add proposer costs for end-to-end latency."
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as target:
        target.write(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return {"output": str(args.output), "rows": len(gold), "scope": result["scope"], "metrics": result["metrics"]}


def main(argv=None):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    proposal = sub.add_parser("prepare")
    proposal.add_argument("--gold", type=Path, required=True)
    proposal.add_argument("--proposals", type=Path, required=True)
    proposal.add_argument("--proposer-receipt", type=Path, required=True)
    proposal.add_argument("--candidate-order-seed", type=int)
    proposal.add_argument("--output", type=Path, required=True)
    evaluation = sub.add_parser("score")
    evaluation.add_argument("--gold", type=Path, required=True)
    evaluation.add_argument("--predictions", type=Path, required=True)
    evaluation.add_argument("--oracle-diagnostic", action="store_true")
    evaluation.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = prepare(args) if args.command == "prepare" else score(args)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
