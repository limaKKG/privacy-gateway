import argparse
import json
import random
import resource
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

from ..assets import sha256
from ..detection import DetectionEngine, GLiNERDetector, merge_spans
from ..personal import PersonalPolicy
from ..vault import Masker, Vault
from .data import read_rows
from .resources import evaluation_slot, lower_cli_priority, thread_count


def sample_rows(rows, limit, seed):
    rng = random.Random(seed)
    rng.shuffle(rows)
    groups, languages = set(), defaultdict(list)
    for row in rows:
        if row["group_id"] not in groups:
            groups.add(row["group_id"])
            languages[row["language"]].append(row)
    chosen = []
    while any(languages.values()) and (not limit or len(chosen) < limit):
        for language in sorted(languages):
            if languages[language] and (not limit or len(chosen) < limit):
                chosen.append(languages[language].pop())
    return chosen


def score(rows, engine, profile="project"):
    totals = defaultdict(float)
    groups = defaultdict(lambda: defaultdict(float))
    labels = defaultdict(lambda: defaultdict(float))
    language_labels = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    latencies, cases = [], []
    policy = PersonalPolicy()
    excluded = {"PRIVATE_ORG", "PRIVATE_LOCATION_OR_PATH"} if profile == "contacts" else set()
    for row in rows:
        start = time.perf_counter()
        spans = merge_spans(
            list(engine.detect(row["text"], profile)) + policy.spans(row["text"]), len(row["text"])
        )
        elapsed = time.perf_counter() - start
        latencies.append(elapsed * 1000)
        gold = {
            (x["start"], x["end"], x["label"]) for x in row["spans"] if x["label"] not in excluded
        }
        scored_spans = [
            x
            for x in spans
            if row["source"] != "alrosait/pii-synthetic-ru" or x.label in {"PERSON", "ADDRESS"}
        ]
        predicted = {(x.start, x.end, x.label) for x in scored_spans}
        gold_chars = {i for a, b, _ in gold for i in range(a, b)}
        predicted_chars = {i for a, b, _ in predicted for i in range(a, b)}
        complete = partial = 0
        for label in {item[2] for item in gold | predicted}:
            expected = {item for item in gold if item[2] == label}
            found = {item for item in predicted if item[2] == label}
            full = part = 0
            for a, b, _ in expected:
                covered = sum(i in predicted_chars for i in range(a, b))
                full += covered == b - a
                part += 0 < covered < b - a
            complete += full
            partial += part
            for counts in (labels[label], language_labels[row["language"]][label]):
                counts["gold"] += len(expected)
                counts["predicted"] += len(found)
                counts["true_positive"] += len(expected & found)
                counts["fully_covered"] += full
                counts["partially_covered"] += part
                counts["completely_missed"] += len(expected) - full - part
        remaining = bool(gold_chars - predicted_chars)

        class FixedDetector:
            def detect(self, text, profile):
                return spans

        vault = Vault()
        masked = Masker(FixedDetector(), vault, profile).text(row["text"])
        literal_leak = any(row["text"][a:b] in masked for a, b, _ in gold)
        item = {
            "examples": 1,
            "gold": len(gold),
            "predicted": len(predicted),
            "true_positive": len(gold & predicted),
            "fully_covered": complete,
            "partially_covered": partial,
            "completely_missed": len(gold) - complete - partial,
            "gold_chars": len(gold_chars),
            "covered_chars": len(gold_chars & predicted_chars),
            "extra_chars": len(predicted_chars - gold_chars),
            "allowed_chars": len(row["text"]) - len(gold_chars),
            "examples_with_uncovered_gold": int(remaining),
            "examples_with_literal_gold_in_masked_text": int(literal_leak),
            "negative_examples": int(not gold),
            "negative_false_positive_examples": int(not gold and bool(predicted)),
        }
        for key, value in item.items():
            totals[key] += value
            groups[row["language"]][key] += value
        cases.append(
            {
                "id": row["id"],
                "group_id": row["group_id"],
                "language": row["language"],
                "exact_tp": item["true_positive"],
                "gold": len(gold),
                "predicted": len(predicted),
                "fully_covered": complete,
                "uncovered_gold": remaining,
                "extra_chars": item["extra_chars"],
                "latency_ms": round(elapsed * 1000, 3),
            }
        )
        vault.wipe()

    def summarize_label(counts):
        precision = counts["true_positive"] / max(1, counts["predicted"])
        recall = counts["true_positive"] / max(1, counts["gold"])
        return {
            **dict(counts),
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / max(1e-12, precision + recall),
            "entity_coverage": counts["fully_covered"] / max(1, counts["gold"]),
        }

    def summarize(counts):
        return {
            **summarize_label(counts),
            "character_coverage": counts["covered_chars"] / max(1, counts["gold_chars"]),
            "extra_masked_character_rate": counts["extra_chars"] / max(1, counts["allowed_chars"]),
            "uncovered_gold_example_rate": counts["examples_with_uncovered_gold"]
            / max(1, counts["examples"]),
        }

    ordered = sorted(latencies)
    return {
        "overall": summarize(totals),
        "by_language": {k: summarize(v) for k, v in groups.items()},
        "by_label": {k: summarize_label(v) for k, v in labels.items()},
        "by_language_label": {
            lang: {label: summarize_label(counts) for label, counts in sorted(per_label.items())}
            for lang, per_label in sorted(language_labels.items())
        },
        "latency_ms": {
            "p50": statistics.median(ordered),
            "p95": ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))],
            "max": max(ordered),
        },
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--split", choices=["dev", "calibration", "public_eval"], default="dev")
    parser.add_argument("--public-evaluation", action="store_true")
    parser.add_argument("--model", default="models/gliner-pii")
    parser.add_argument("--detector", choices=["gliner", "rules"], default="gliner")
    parser.add_argument("--profile", choices=["contacts", "project"], default="project")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--threads", type=thread_count, default=1, help="CPU inference threads (default: 1)"
    )
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("runs/evaluation.json"))
    args = parser.parse_args()
    if args.split == "public_eval" and not args.public_evaluation:
        parser.error(
            "Public evaluation is excluded from automatic tuning; pass --public-evaluation explicitly"
        )
    if args.limit < 0:
        parser.error("Limit must be nonnegative")
    lower_cli_priority()
    evaluate(args)


@evaluation_slot()
def evaluate(args):
    path = args.data_root / "prepared" / (args.split + ".jsonl.gz")
    manifest = json.loads((args.data_root / "prepared/manifest.json").read_text())
    if sha256(path) != manifest["splits"][args.split]["sha256"]:
        raise ValueError("Dataset checksum mismatch")
    rows = sample_rows(list(read_rows(path)), args.limit, args.seed)
    if not rows:
        raise ValueError("Empty evaluation set")
    started = time.monotonic()
    model = (
        GLiNERDetector(args.model, args.threshold, threads=args.threads)
        if args.detector == "gliner"
        else None
    )
    cold = time.monotonic() - started
    engine = DetectionEngine(model)
    result = score(rows, engine, args.profile)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result.update(
        detector=args.detector,
        profile=args.profile,
        model=args.model if model else None,
        model_manifest_sha256=sha256(Path(args.model) / "manifest.json") if model else None,
        split=args.split,
        threshold=args.threshold,
        inference_threads=args.threads if model else None,
        seed=args.seed,
        dataset_sha256=sha256(path),
        selection="one example per template group, round-robin language sampling",
        cold_load_seconds=cold,
        peak_process_rss_bytes=peak if sys.platform == "darwin" else peak * 1024,
        evaluation_scope="offline text masking; RU upstream scored only on PERSON/ADDRESS; not agent utility or observed network egress; synthetic annotations not manually audited",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(
        json.dumps({k: v for k, v in result.items() if k != "cases"}, indent=2, ensure_ascii=False)
    )


if __name__ == "__main__":
    main()
