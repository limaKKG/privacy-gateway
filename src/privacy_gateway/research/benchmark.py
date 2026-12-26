import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import resource
import statistics
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from ..assets import sha256
from ..detection import DetectionEngine, GLiNERDetector
from ..streaming import TextRestorer
from ..vault import Vault
from .data import read_rows
from .evaluate import sample_rows, score
from .resources import evaluation_slot, lower_cli_priority, thread_count


def freeze(data_root, output, limit, seed):
    if output.exists():
        raise ValueError("Benchmark directory already exists")
    source = data_root / "prepared/public_eval.jsonl.gz"
    manifest = json.loads((data_root / "prepared/manifest.json").read_text())
    if sha256(source) != manifest["splits"]["public_eval"]["sha256"]:
        raise ValueError("Dataset checksum mismatch")
    rows = sample_rows(list(read_rows(source)), limit, seed)
    output.mkdir(parents=True)
    path = output / "corpus.jsonl"
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    )
    result = {
        "suite_id": "privacy-text-v1",
        "seed": seed,
        "examples": len(rows),
        "source_split": "public_eval",
        "source_sha256": sha256(source),
        "corpus_sha256": sha256(path),
        "languages": dict(Counter(row["language"] for row in rows)),
        "sources": dict(Counter(row["source"] for row in rows)),
        "selection": "one example per group, round-robin languages; frozen before model changes",
        "limitations": [
            "Synthetic public data",
            "Russian source scores only PERSON and ADDRESS",
            "Not agent task utility",
            "No cloud requests",
        ],
    }
    (output / "manifest.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    return result


def restoration_benchmark():
    vault = Vault()
    contact = vault.bind('Анна "Соколова"\nanna@example.org', "PERSON")
    secret = vault.bind("synthetic-secret-never-restore", "SECRET")
    texts = [contact, "До " + contact + " после", contact + contact, contact + " " + secret]
    elapsed, count = [], 0
    for value in texts:
        expected = vault.restore(value)
        for split in range(len(value) + 1):
            start = time.perf_counter()
            restorer = TextRestorer(vault)
            actual = (
                restorer.feed(value[:split])
                + restorer.feed(value[split:])
                + restorer.feed("", True)
            )
            elapsed.append((time.perf_counter() - start) * 1000)
            if actual != expected or "synthetic-secret-never-restore" in actual:
                raise ValueError("Restoration invariant failed")
            count += 1
    return {
        "split_positions": count,
        "passed": count,
        "p50_ms": statistics.median(elapsed),
        "p95_ms": sorted(elapsed)[int(0.95 * len(elapsed))],
    }


def wilson(success, total):
    if not total:
        return [0, 1]
    z = 1.959963984540054
    ratio = success / total
    center = (ratio + z * z / (2 * total)) / (1 + z * z / total)
    half = (
        z
        * math.sqrt(ratio * (1 - ratio) / total + z * z / (4 * total * total))
        / (1 + z * z / total)
    )
    return [max(0, center - half), min(1, center + half)]


@evaluation_slot()
def run(suite, model_path, detector, threshold, output, publish=None, profile="project", threads=1):
    if threads < 1:
        raise ValueError("Thread count must be positive")
    manifest = json.loads((suite / "manifest.json").read_text())
    if sha256(suite / "corpus.jsonl") != manifest["corpus_sha256"]:
        raise ValueError("Benchmark corpus checksum mismatch")
    rows = read_rows(suite / "corpus.jsonl")
    started = time.perf_counter()
    model = GLiNERDetector(model_path, threshold, threads=threads) if detector == "gliner" else None
    cold = time.perf_counter() - started
    engine = DetectionEngine(model)
    for _ in range(2):
        engine.detect("This is a public technical description of a sorting algorithm.", profile)
    result = score(rows, engine, profile)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    overall = result["overall"]
    result.update(
        {
            "suite": manifest,
            "date": datetime.now(timezone.utc).isoformat(),
            "detector": detector,
            "profile": profile,
            "threshold": threshold,
            "inference_threads": threads if model else None,
            "model_manifest_sha256": sha256(Path(model_path) / "manifest.json") if model else None,
            "model_path": str(model_path) if model else None,
            "cold_load_seconds": cold,
            "peak_process_rss_bytes": peak if sys.platform == "darwin" else peak * 1024,
            "hardware": {
                "os": platform.platform(),
                "architecture": platform.machine(),
                "python": platform.python_version(),
            },
            "versions": {
                name: importlib.metadata.version(name)
                for name in ("torch", "gliner", "transformers", "local-privacy-gateway")
            },
            "restoration": restoration_benchmark(),
            "uncovered_example_rate_95ci": wilson(
                overall["examples_with_uncovered_gold"], overall["examples"]
            ),
            "generation_requests": 0,
            "implementation_sha256": hashlib.sha256(
                b"".join(
                    path.read_bytes()
                    for path in sorted(Path(__file__).resolve().parents[1].rglob("*.py"))
                )
            ).hexdigest(),
        }
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    summary = {
        "suite_id": manifest["suite_id"],
        "corpus_sha256": manifest["corpus_sha256"],
        "date": result["date"][:10],
        "profile": profile,
        "model_name": "GLiNER multi PII + правила" if model else "Правила",
        "model_manifest_sha256": result["model_manifest_sha256"],
        "examples": int(overall["examples"]),
        "entity_coverage": overall["entity_coverage"],
        "f1": overall["f1"],
        "extra_masked_character_rate": overall["extra_masked_character_rate"],
        "by_language": {
            language: {
                key: counts[key]
                for key in ("examples", "entity_coverage", "extra_masked_character_rate", "f1")
            }
            for language, counts in result["by_language"].items()
        },
        "latency_p95_ms": result["latency_ms"]["p95"],
    }
    if publish:
        publish.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return {
        **summary,
        "report": str(output),
        "peak_rss_gib": result["peak_process_rss_bytes"] / 1024**3,
        "uncovered_examples": overall["examples_with_uncovered_gold"],
        "restoration": result["restoration"],
    }


def compare(baseline_path, candidate_path, output):
    baseline, candidate = [json.loads(path.read_text()) for path in (baseline_path, candidate_path)]
    if baseline["suite"]["corpus_sha256"] != candidate["suite"]["corpus_sha256"]:
        raise ValueError("Comparison requires the same frozen corpus")
    if baseline["profile"] != candidate["profile"]:
        raise ValueError("Comparison requires the same privacy profile")
    metrics = (
        "f1",
        "precision",
        "recall",
        "entity_coverage",
        "extra_masked_character_rate",
        "uncovered_gold_example_rate",
    )
    result = {
        "baseline_sha256": sha256(baseline_path),
        "candidate_sha256": sha256(candidate_path),
        "suite_id": baseline["suite"]["suite_id"],
        "delta": {key: candidate["overall"][key] - baseline["overall"][key] for key in metrics},
        "delta_by_language": {
            lang: {key: values[key] - baseline["by_language"][lang][key] for key in metrics}
            for lang, values in candidate["by_language"].items()
        },
        "latency_p95_delta_ms": candidate["latency_ms"]["p95"] - baseline["latency_ms"]["p95"],
        "threshold_changed": baseline["threshold"] != candidate["threshold"],
        "same_hardware": baseline["hardware"] == candidate["hardware"],
        "same_inference_threads": (
            baseline["inference_threads"] == candidate["inference_threads"]
            if "inference_threads" in baseline and "inference_threads" in candidate
            else None
        ),
        "baseline_uncovered_95ci": baseline["uncovered_example_rate_95ci"],
        "candidate_uncovered_95ci": candidate["uncovered_example_rate_95ci"],
    }
    matched = {row["id"]: row for row in baseline["cases"]}
    result["paired_examples_improved"] = sum(
        matched[row["id"]]["uncovered_gold"] and not row["uncovered_gold"]
        for row in candidate["cases"]
    )
    result["paired_examples_regressed"] = sum(
        not matched[row["id"]]["uncovered_gold"] and row["uncovered_gold"]
        for row in candidate["cases"]
    )
    if all("extra_chars" in row for report in (baseline, candidate) for row in report["cases"]):
        paired = [
            (matched[row["id"]]["extra_chars"], row["extra_chars"]) for row in candidate["cases"]
        ]
        result["paired_examples_new_excess"] = sum(old == 0 < new for old, new in paired)
        result["paired_examples_cleared_excess"] = sum(new == 0 < old for old, new in paired)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(prog="privacy-benchmark")
    commands = parser.add_subparsers(dest="command", required=True)
    freezing = commands.add_parser("freeze")
    freezing.add_argument("--data-root", type=Path, default=Path("data"))
    freezing.add_argument("--output", type=Path, default=Path("data/benchmark/v1"))
    freezing.add_argument("--limit", type=int, default=1000)
    freezing.add_argument("--seed", type=int, default=20261117)
    running = commands.add_parser("run")
    running.add_argument("--suite", type=Path, default=Path("data/benchmark/v1"))
    running.add_argument("--model", default="models/gliner-pii")
    running.add_argument("--detector", choices=["gliner", "rules"], default="gliner")
    running.add_argument("--profile", choices=["contacts", "project"], default="project")
    running.add_argument("--threshold", type=float, default=0.5)
    running.add_argument(
        "--threads", type=thread_count, default=1, help="CPU inference threads (default: 1)"
    )
    running.add_argument("--output", type=Path, required=True)
    running.add_argument("--publish", type=Path)
    comparison = commands.add_parser("compare")
    comparison.add_argument("--baseline", type=Path, required=True)
    comparison.add_argument("--candidate", type=Path, required=True)
    comparison.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "freeze":
        if args.limit < 1:
            parser.error("A positive limit is required")
        result = freeze(args.data_root, args.output, args.limit, args.seed)
    elif args.command == "run":
        lower_cli_priority()
        result = run(
            args.suite,
            args.model,
            args.detector,
            args.threshold,
            args.output,
            args.publish,
            args.profile,
            args.threads,
        )
    else:
        result = compare(args.baseline, args.candidate, args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
