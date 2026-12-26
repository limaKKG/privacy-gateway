"""Deterministic, bounded span rewards; Unicode Python offsets, no normalization."""

import json

from .sources import TRAIN_LABELS


def validate_spans(text, spans, labels=None, *, duplicates=False):
    allowed = set(TRAIN_LABELS if labels is None else labels)
    if not isinstance(text, str) or not isinstance(spans, list):
        raise ValueError("text must be str and spans must be list")
    if len(spans) > max(32, len(text) * 2):
        raise ValueError("too many spans")
    result = []
    for item in spans:
        if not isinstance(item, dict) or set(item) != {"start", "end", "label"}:
            raise ValueError("span must have exactly start, end, label")
        start, end, label = item["start"], item["end"], item["label"]
        if type(start) is not int or type(end) is not int:
            raise ValueError("offsets must be integers")
        if not 0 <= start < end <= len(text) or label not in allowed:
            raise ValueError("span outside original text or unknown label")
        result.append((start, end, label))
    if not duplicates and len(set(result)) != len(result):
        raise ValueError("duplicate spans")
    return result


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def parse_completion(text, completion, labels=None):
    if not isinstance(completion, str) or len(completion) > max(4096, len(text) * 128):
        raise ValueError("completion missing or too large")
    raw = json.loads(completion, object_pairs_hook=_unique_object)
    return validate_spans(text, raw, labels, duplicates=True)


def span_reward(text, gold_spans, completion, labels=None):
    """Strict exact-span F1 minus duplicates and unnecessary masked characters.

    Invalid gold data is an input error, never a rewarded negative example.
    A perfect empty prediction on genuinely empty gold earns 1.0. Malformed
    completions earn -1.0. Every return is bounded to [-1, 1].
    """
    gold = set(validate_spans(text, gold_spans, labels))
    try:
        raw = parse_completion(text, completion, labels)
    except (ValueError, TypeError, json.JSONDecodeError):
        return {"reward": -1.0, "parse_valid": False, "exact_f1": 0.0,
                "duplicate_penalty": 0.0, "extra_mask_penalty": 0.0}
    predicted = set(raw)
    true_positive = len(predicted & gold)
    f1 = 1.0 if not predicted and not gold else 2 * true_positive / (len(predicted) + len(gold))
    duplicate_penalty = (len(raw) - len(predicted)) / max(1, len(raw))
    gold_chars = {i for start, end, _ in gold for i in range(start, end)}
    masked_chars = {i for start, end, _ in predicted for i in range(start, end)}
    extra_mask_penalty = len(masked_chars - gold_chars) / max(1, len(text))
    reward = max(-1.0, min(1.0, f1 - duplicate_penalty - extra_mask_penalty))
    return {"reward": reward, "parse_valid": True, "exact_f1": f1,
            "duplicate_penalty": duplicate_penalty, "extra_mask_penalty": extra_mask_penalty}


legacy_span_reward = span_reward


def privacy_reward(text, gold_spans, completion, labels=None, *, representation="offsets"):
    gold = set(validate_spans(text, gold_spans, labels))
    try:
        if representation == "offsets":
            raw = parse_completion(text, completion, labels)
        elif representation == "grounded":
            from .representation import parse_grounded

            raw = validate_spans(text, parse_grounded(text, completion, labels), labels)
        else:
            raise ValueError("unsupported reward representation")
    except (ValueError, TypeError, json.JSONDecodeError, RecursionError):
        return {"reward": -1.0, "parse_valid": False, "reward_version": "privacy-coverage-v2",
                "exact_f1": 0.0, "duplicate_penalty": 0.0, "extra_mask_penalty": 0.0,
                "weighted_full_coverage": 0.0, "weighted_leaked_fraction": None,
                "missed_secret_fraction": None}
    predicted = set(raw)
    f1 = 1.0 if not predicted and not gold else 2 * len(predicted & gold) / (len(predicted) + len(gold))
    masked = {i for start, end, _ in predicted for i in range(start, end)}
    private = {i for start, end, _ in gold for i in range(start, end)}
    excess = len(masked - private) / max(1, len(text))
    excess_nonprivate = len(masked - private) / max(1, len(text) - len(private))
    duplicates = (len(raw) - len(predicted)) / max(1, len(raw))
    coverage, leaked, weight_sum, secrets, missed = 0.0, 0.0, 0.0, 0, 0
    for start, end, label in gold:
        weight = 4.0 if label == "SECRET" else (2.0 if label == "PERSON" else 1.0)
        missing = len(set(range(start, end)) - masked)
        weight_sum += weight
        coverage += weight * (missing == 0)
        leaked += weight * missing / (end - start)
        if label == "SECRET":
            secrets += 1
            missed += missing > 0
    coverage = coverage / weight_sum if weight_sum else 1.0
    leaked = leaked / weight_sum if weight_sum else 0.0
    missed_rate = missed / secrets if secrets else 0.0
    value = (.7 * coverage + .3 * f1 - .7 * leaked - .5 * missed_rate
             - excess - .25 * duplicates)
    return {"reward": max(-1.0, min(1.0, value)), "parse_valid": True,
            "reward_version": "privacy-coverage-v2", "exact_f1": f1,
            "duplicate_penalty": duplicates, "extra_mask_penalty": excess,
            "excess_nonprivate_fraction": excess_nonprivate,
            "weighted_full_coverage": coverage, "weighted_leaked_fraction": leaked,
            "missed_secret_fraction": missed_rate}


def grpo_rewards(completions, text, gold_spans, representation="offsets", **_):
    """TRL-shaped deterministic adapter; this does not implement a GRPO trainer."""
    if not len(completions) == len(text) == len(gold_spans):
        raise ValueError("reward batch lengths differ")
    result = []
    for completion, original, gold in zip(completions, text, gold_spans):
        if isinstance(completion, list):
            completion = completion[0].get("content", "") if len(completion) == 1 else ""
        result.append(privacy_reward(original, gold, completion, representation=representation)["reward"])
    return result
