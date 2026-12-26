import json

from .representation import exact_occurrences, unique_object
from .rewards import validate_spans

ACTIONS = {"MASK", "KEEP"}
ORACLE_ORIGINS = {"oracle_annotation", "synthetic_oracle"}


def make_candidates(text, proposed_spans, *, origin, proposer):
    if not isinstance(origin, str) or not origin or not isinstance(proposer, dict) or not proposer:
        raise ValueError("candidate origin and proposer provenance are required")
    parsed = validate_spans(text, [{k: s[k] for k in ("start", "end", "label")}
                                   for s in proposed_spans])
    return [{"id": f"c{i}", "start": start, "end": end, "label": label,
             "text": text[start:end], "hard_mask": label == "SECRET"}
            for i, (start, end, label) in enumerate(sorted(parsed))]


def validate_candidates(text, candidates):
    if not isinstance(candidates, list) or len(candidates) > max(32, len(text) * 2):
        raise ValueError("candidates must be a bounded list")
    identifiers = set()
    for item in candidates:
        if not isinstance(item, dict):
            raise ValueError("candidate must be object")
        identifier = item.get("id")
        if not isinstance(identifier, str) or not identifier or identifier in identifiers:
            raise ValueError("missing or duplicate candidate ID")
        identifiers.add(identifier)
        if type(item.get("hard_mask")) is not bool:
            raise ValueError("candidate hard_mask must be boolean")
        if item.get("label") == "SECRET" and not item["hard_mask"]:
            raise ValueError("SECRET cannot be delegated to KEEP")
    parsed = validate_spans(text, [{k: s[k] for k in ("start", "end", "label")}
                                   for s in candidates])
    for item, (start, end, _) in zip(candidates, parsed, strict=True):
        if item.get("text") != text[start:end]:
            raise ValueError("candidate surface differs from original text")
    return candidates


def policy_payload(text, candidates):
    validate_candidates(text, candidates)
    public = []
    for item in candidates:
        start, end = item["start"], item["end"]
        public.append({"id": item["id"], "text": item["text"], "label": item["label"],
                       "occurrence": exact_occurrences(text, item["text"]).index(start) + 1,
                       "context_before": text[max(0, start - 160):start],
                       "context_after": text[end:end + 160], "hard_mask": item["hard_mask"]})
    return json.dumps({"text": text, "candidates": public}, ensure_ascii=False,
                      separators=(",", ":"))


def policy_target(text, candidates, private_spans):
    validate_candidates(text, candidates)
    gold = validate_spans(text, [{k: s[k] for k in ("start", "end", "label")}
                                for s in private_spans])
    return {c["id"]: "MASK" if c["hard_mask"] or any(
        c["start"] < end and start < c["end"] for start, end, _ in gold) else "KEEP"
        for c in candidates}


def parse_policy(text, candidates, completion):
    validate_candidates(text, candidates)
    if not isinstance(completion, str) or len(completion) > max(4096, 128 * len(candidates)):
        raise ValueError("policy completion absent or too large")
    decisions = json.loads(completion, object_pairs_hook=unique_object)
    if (not isinstance(decisions, dict) or set(decisions) != {c["id"] for c in candidates}
            or any(not isinstance(a, str) or a not in ACTIONS for a in decisions.values())):
        raise ValueError("policy must classify every candidate exactly once with MASK or KEEP")
    overrides = []
    for candidate in candidates:
        if candidate["hard_mask"] and decisions[candidate["id"]] != "MASK":
            overrides.append(candidate["id"])
            decisions[candidate["id"]] = "MASK"
    spans = [{k: c[k] for k in ("start", "end", "label")} for c in candidates
             if decisions[c["id"]] == "MASK"]
    return {"decisions": decisions, "spans": spans, "hard_mask_overrides": overrides,
            "blocked": False, "parse_error": None}


def apply_policy(text, candidates, completion):
    try:
        return parse_policy(text, candidates, completion)
    except (ValueError, KeyError, TypeError, RecursionError) as exc:
        return {"decisions": {}, "spans": [], "hard_mask_overrides": [],
                "blocked": True, "parse_error": str(exc)}


def _chars(spans):
    return {i for span in spans for i in range(span["start"], span["end"])}


def evaluate_policy_rows(rows, predictions, *, require_blind=False):
    gold = {row["id"]: row for row in rows}
    predicted = {row["id"]: row for row in predictions}
    if not gold or len(gold) != len(rows) or len(predicted) != len(predictions) or gold.keys() != predicted.keys():
        raise ValueError("policy evaluation requires unique matching IDs")
    counts = dict.fromkeys(("documents", "blocked_documents", "allowed_documents", "gold_spans",
                           "protected_spans", "proposer_covered_spans", "oracle_covered_spans",
                           "allowed_documents_with_leaks", "allowed_extra_masked_chars",
                           "allowed_nonprivate_chars", "hard_mask_overrides"), 0)
    details, origins = [], set()
    for identifier, row in gold.items():
        text, candidates = row["text"], row["candidates"]
        validate_candidates(text, candidates)
        origin, proposer = row.get("candidate_origin"), row.get("proposer")
        if not origin or not isinstance(proposer, dict) or not proposer:
            raise ValueError("missing candidate provenance")
        if require_blind and (origin in ORACLE_ORIGINS or proposer.get("uses_gold") is not False):
            raise ValueError("end-to-end evaluation forbids oracle or unspecified proposals")
        origins.add(origin)
        spans = [{k: s[k] for k in ("start", "end", "label")} for s in row["spans"]]
        validate_spans(text, spans)
        private, proposed = _chars(spans), _chars(candidates)
        oracle = policy_target(text, candidates, spans)
        oracle_mask = _chars([c for c in candidates if oracle[c["id"]] == "MASK"])
        result = apply_policy(text, candidates, predicted[identifier].get("completion"))
        mask = _chars(result["spans"])
        leak = bool(private - mask) and not result["blocked"]
        def covered(chars):
            return sum(set(range(s["start"], s["end"])) <= chars for s in spans)
        counts["documents"] += 1
        counts["gold_spans"] += len(spans)
        counts["blocked_documents"] += result["blocked"]
        counts["allowed_documents"] += not result["blocked"]
        counts["protected_spans"] += len(spans) if result["blocked"] else covered(mask)
        counts["proposer_covered_spans"] += covered(proposed)
        counts["oracle_covered_spans"] += covered(oracle_mask)
        counts["allowed_documents_with_leaks"] += leak
        counts["hard_mask_overrides"] += len(result["hard_mask_overrides"])
        if not result["blocked"]:
            counts["allowed_extra_masked_chars"] += len(mask - private)
            counts["allowed_nonprivate_chars"] += len(text) - len(private)
        details.append({"id": identifier, "language": row.get("language"),
                        "group_id": row.get("group_id"), "blocked": result["blocked"],
                        "leak": leak, "parse_error": result["parse_error"]})
    def ratio(a, b):
        return counts[a] / counts[b] if counts[b] else None
    return {"counts": counts, "metrics": {
        "block_rate": ratio("blocked_documents", "documents"),
        "allowed_document_leak_rate": ratio("allowed_documents_with_leaks", "allowed_documents"),
        "overall_document_leak_rate": ratio("allowed_documents_with_leaks", "documents"),
        "protected_entity_fraction_including_blocks": ratio("protected_spans", "gold_spans"),
        "proposer_full_coverage": ratio("proposer_covered_spans", "gold_spans"),
        "oracle_candidate_full_coverage": ratio("oracle_covered_spans", "gold_spans"),
        "allowed_extra_mask_fraction": ratio("allowed_extra_masked_chars", "allowed_nonprivate_chars")},
        "candidate_origins": sorted(origins), "blind_proposals_required": require_blind,
        "documents": details,
        "limitations": ["Candidate-only decisions cannot recover unproposed characters.",
                        "Blocked documents preserve privacy by withholding all task utility.",
                        "Oracle-proposal scores do not establish end-to-end system quality."]}
