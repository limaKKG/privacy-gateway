import hashlib
import json
import random
from collections import Counter, defaultdict

DATA_SELECTION_SEED = 42


def stratified_rows(rows, limit, seed=DATA_SELECTION_SEED, *, key="language"):
    if type(limit) is not int or limit < 0 or type(seed) is not int:
        raise ValueError("limit must be nonnegative and seed an integer")
    groups, identifiers = defaultdict(list), set()
    for row in rows:
        identifier, stratum = row.get("id"), row.get(key)
        if not isinstance(identifier, str) or not identifier or identifier in identifiers:
            raise ValueError("missing or duplicate example ID")
        if not isinstance(stratum, str) or not stratum:
            raise ValueError("missing stratum")
        identifiers.add(identifier)
        groups[stratum].append(row)
    for stratum, members in groups.items():
        members.sort(key=lambda row: row["id"])
        random.Random(f"{seed}:{key}:{stratum}").shuffle(members)
    count = len(identifiers) if limit == 0 else min(limit, len(identifiers))
    result, cursors = [], Counter()
    strata = sorted(groups)
    random.Random(f"{seed}:{key}:order").shuffle(strata)
    while len(result) < count:
        for stratum in strata:
            if cursors[stratum] < len(groups[stratum]):
                result.append(groups[stratum][cursors[stratum]])
                cursors[stratum] += 1
                if len(result) == count:
                    break
    return result


def selection_receipt(rows, *, seed=DATA_SELECTION_SEED, strategy="language_balanced"):
    identifiers = sorted(row["id"] for row in rows)
    return {"strategy": strategy, "data_selection_seed": seed, "rows": len(rows),
            "selected_ids": identifiers,
            "selected_ids_sha256": hashlib.sha256(json.dumps(identifiers).encode()).hexdigest(),
            "languages": dict(sorted(Counter(row["language"] for row in rows).items())),
            "sources": dict(sorted(Counter(row.get("source", "unknown") for row in rows).items())),
            "groups": len({row.get("group_id", row["id"]) for row in rows}),
            "scenario_families": len({row.get("scenario_family", row["id"]) for row in rows}),
            "population_weighted": False}


def validate_review_receipt(receipt, manifest_sha256, selected_ids, *, guideline=None):
    if not isinstance(receipt, dict) or receipt.get("manifest_sha256") != manifest_sha256:
        raise ValueError("review is missing or belongs to a different dataset")
    if receipt.get("status") != "approved" or not receipt.get("reviewer") or not receipt.get("reviewed_at"):
        raise ValueError("reviewer approval and date required for model selection")
    if (receipt.get("scope") != "development_model_selection"
            or receipt.get("reviewer_role") not in {"human_annotator", "human_adjudicator"}
            or not isinstance(receipt.get("guideline_version"), str)
            or not receipt["guideline_version"]
            or (guideline is not None and receipt["guideline_version"] != guideline)):
        raise ValueError("review must bind annotation guideline, human role and selection scope")
    reviewed = receipt.get("reviewed_ids")
    if not isinstance(reviewed, list) or not set(selected_ids) <= set(reviewed):
        raise ValueError("selected development examples lack review approval")
    if receipt.get("unresolved", []) or receipt.get("method") != "human_annotation_review":
        raise ValueError("unresolved or nonhuman review cannot authorize scientific selection")
    return True
