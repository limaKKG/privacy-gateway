import argparse
import hashlib
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "research/expansion/evidence.json"
SHARED = {"PERSON", "CONTACT_EMAIL", "CONTACT_PHONE", "ADDRESS", "SECRET"}
RATES = dict(
    L=("secret_missed", "secret_docs"),
    B=("secret_exact", "secrets"),
    D=("missed", "positive"),
    E=("extra", "outside"),
    C=("clean_changed", "clean"),
    J=("pair_success", "pairs"),
    typed_secret_recall=("secret_typed", "secrets"),
    known_char_recall=("covered", "required"),
    candidate_fp=("decoy_hit", "decoys"),
)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    with path.open(encoding="utf-8") as f:
        for record in f:
            yield json.loads(record)


def save(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


def frozen_file(data, name):
    path = data / name
    if sha(path) != json.loads(EVIDENCE.read_text())["files"][name]:
        raise ValueError(f"{name} outside the frozen study")
    return path


def project(args):
    sys.path.insert(0, str(ROOT / "src"))
    from privacy_gateway.research.baselines import create_adapter

    path = frozen_file(args.data, "dev.blind.jsonl")
    args.output.mkdir(parents=True, exist_ok=False)
    adapter = create_adapter(args.adapter, args.model, device="cpu", threads=2)
    result = args.output / "predictions.jsonl"
    times, failed = [], 0
    with result.open("x", encoding="utf-8") as f:
        for item in read(path):
            if set(item) != {"id", "text"}:
                raise ValueError("unblinded input")
            t = time.perf_counter_ns()
            try:
                raw = adapter.predict(item["text"], {})
                p = {
                    k: [{a: s[a] for a in ("start", "end", "label")} for s in raw[k]]
                    for k in ("native_spans", "spans")
                }
            except Exception as exc:
                p = dict(spans=[], parse_error=type(exc).__name__)
                failed += 1
            times.append((time.perf_counter_ns() - t) / 1e6)
            f.write(json.dumps(dict(id=item["id"], **p), sort_keys=True) + "\n")
    receipt = dict(
        adapter=args.adapter,
        input_sha256=sha(path),
        predictions_sha256=sha(result),
        documents=len(times),
        invalid=failed,
        p95_ms=sorted(times)[math.ceil(len(times) * 0.95) - 1],
        model_training_executed=False,
        device="cpu",
        metadata=adapter.metadata,
    )
    save(args.output / "receipt.json", receipt)
    print("documents", len(times), "invalid", failed, flush=True)


def intervals(raw, size):
    if not isinstance(raw, list):
        raise ValueError("invalid span list")
    result = set()
    for s in raw:
        a, b, label = s["start"], s["end"], s["label"]
        if (
            type(a) is not int
            or type(b) is not int
            or not 0 <= a < b <= size
            or not isinstance(label, str)
            or not label.strip()
        ):
            raise ValueError("invalid Unicode span")
        if (a, b, label) in result:
            raise ValueError("duplicate span")
        result.add((a, b, label))
    return result


def event(row, pred):
    text = row["text"]
    size = len(text)
    gold = intervals(row["spans"], size)
    full = row["supervision"] == "complete"
    invalid = bool(
        pred.get("parse_error") or pred.get("error") or pred.get("inference_executed") is False
    )
    native = set() if invalid else intervals(pred.get("native_spans", pred.get("spans")), size)
    typed = set() if invalid else intervals(pred.get("spans"), size)
    bounds = {(a, b) for a, b, _ in native}
    if not all((a, b) in bounds for a, b, _ in typed):
        raise ValueError("canonical span without native mask")
    mask = bytearray(size)
    for a, b in bounds:
        mask[a:b] = b"\1" * (b - a)
    secret_doc = any(label == "SECRET" for _, _, label in gold)
    c = Counter(
        documents=1, invalid=int(invalid), positive=int(bool(gold)), secret_docs=int(secret_doc)
    )
    c["missed"] = c["secret_missed"] = 0
    c["secret_exact"] = c["secret_typed"] = c["secrets"] = 0
    c["decoys"] = c["decoy_hit"] = 0
    for a, b in row.get("hard_negatives", []):
        c["decoys"] += 1
        c["decoy_hit"] += int(any(mask[a:b]))
    for a, b, label in gold:
        hidden = mask[a:b].count(1)
        missed = hidden != b - a
        c["missed"] |= int(missed)
        c["required"] += b - a
        c["covered"] += hidden
        c["gold_" + label] += 1
        c["exact_" + label] += int((a, b, label) in typed)
        c["covered_" + label] += int(not missed)
        if label == "SECRET":
            c["secrets"] += 1
            c["secret_missed"] |= int(missed)
            c["secret_exact"] += int((a, b) in bounds)
            c["secret_typed"] += int((a, b, label) in typed)
            c["secret_untouched"] += int(not hidden)
            c["secret_alphanumeric_exposed"] += int(
                missed and any(not mask[j] and text[j].isalnum() for j in range(a, b))
            )
            c["secret_partial"] += int(missed and hidden > 0)
            c["secret_clipped_left"] += int(hidden > 0 and not mask[a])
            c["secret_clipped_right"] += int(hidden > 0 and not mask[b - 1])
            c["secret_internal_hole"] += int(missed and mask[a] and mask[b - 1])
            c["secret_split"] += int(sum(x < b and y > a for x, y in bounds) > 1)
            c["secret_spill_left"] += int(any(x < a < y for x, y in bounds))
            c["secret_spill_right"] += int(any(x < b < y for x, y in bounds))
            c["secret_wrong_type_or_unmapped"] += int(
                (a, b) in bounds and (a, b, label) not in typed
            )
    if full:
        c["merged_gold_spans"] = sum(
            sum(i < b and j > a for i, j, _ in gold) > 1 for a, b in bounds
        )
        c["extra"] = sum(mask) - c["covered"]
        c["outside"] = size - c["required"]
        c["clean"] = int(not gold)
        c["clean_changed"] = int(not gold and bool(bounds))
        c["perfect_binary"] = int(not invalid and not c["extra"] and not c["missed"])
        for name, actual, guessed in (
            ("typed", gold, typed),
            ("untyped", {(a, b) for a, b, _ in gold}, bounds),
            ("shared", {v for v in gold if v[2] in SHARED}, {v for v in typed if v[2] in SHARED}),
            (
                "typed_secret",
                {v for v in gold if v[2] == "SECRET"},
                {v for v in typed if v[2] == "SECRET"},
            ),
        ):
            c[name + "_hits"] = len(actual & guessed)
            c[name + "_gold"] = len(actual)
            c[name + "_pred"] = len(guessed)
    return c


def ratio(a, b):
    return a / b if b else None


def summary(c):
    rates = {k: ratio(c[a], c[b]) for k, (a, b) in RATES.items()}
    for k in ("typed", "untyped", "shared", "typed_secret"):
        rates[k + "_f1"] = ratio(2 * c[k + "_hits"], c[k + "_gold"] + c[k + "_pred"])
    return dict(counts=dict(c), rates=rates)


def measure(gold, path):
    scores, twins = {}, defaultdict(list)
    for pred in read(path):
        i = pred["id"]
        if i not in gold or i in scores:
            raise ValueError("unknown or repeated prediction ID")
        r = gold[i]
        scores[i] = event(r, pred)
        if r.get("pair_id"):
            twins[r["pair_id"]].append(i)
    if scores.keys() != gold.keys():
        raise ValueError("missing predictions")
    for group in twins.values():
        if len(group) != 2:
            raise ValueError("incomplete pair")
        chosen = next(k for k in group if scores[k]["secret_docs"])
        scores[chosen]["pairs"] = 1
        scores[chosen]["pair_success"] = int(all(scores[k]["perfect_binary"] for k in group))
    by_source, slices, clusters = (
        defaultdict(Counter),
        defaultdict(Counter),
        defaultdict(lambda: defaultdict(Counter)),
    )
    for k, r in gold.items():
        src = r["source"]
        by_source[src].update(scores[k])
        clusters[src][r["family"]].update(scores[k])
        length = len(r["text"])
        for kind, name in [
            ("length", "short" if length <= 256 else "medium" if length <= 1024 else "long"),
            *((h, r[h]) for h in ("language", "code_language", "case", "role")),
        ]:
            slices["/".join([src, kind, name])].update(scores[k])
    sources = {k: summary(v) for k, v in by_source.items()}
    challenge = [
        summary(slices["challenge/language/" + lg])["rates"] for lg in ("ru", "en", "mixed")
    ]
    macro = {
        k: sum(r[k] for r in challenge) / 3
        for k in challenge[0]
        if all(r[k] is not None for r in challenge)
    }
    return (
        dict(
            sha256=sha(path),
            sources=sources,
            challenge_language_mean=macro,
            slices={k: summary(v) for k, v in slices.items()},
        ),
        clusters,
        scores,
    )


def compare(gold, candidate, reference):
    results = {}
    for source, cc in candidate[1].items():
        rc = reference[1][source]
        names = sorted(cc)
        n = len(names)
        rng = np.random.default_rng(42)
        total = sum(c["documents"] for c in cc.values())
        item = dict(
            families=n,
            largest_family_share=max(c["documents"] for c in cc.values()) / total,
            rates={},
        )
        participating = [k for k, r in gold.items() if r["source"] == source]
        metrics = list(RATES)
        data = np.asarray(
            [[[cc[i][a] - rc[i][a], cc[i][b]] for a, b in RATES.values()] for i in names],
            dtype=np.int64,
        )
        if any(cc[i][b] != rc[i][b] for i in names for _, b in RATES.values()):
            raise ValueError("paired denominator mismatch")
        sums = data.sum(axis=0)
        leave = sums[None] - data
        draws = np.concatenate([data[rng.integers(0, n, (50, n))].sum(axis=1) for _ in range(40)])
        for j, k in enumerate(metrics):
            if sums[j, 1] == 0:
                continue

            def bounds(x):
                valid = x[:, j, 1] > 0
                return 100 * x[valid, j, 0] / x[valid, j, 1]

            ci, loo = bounds(draws), bounds(leave)
            a, b = RATES[k]
            row = dict(
                delta_pp=float(100 * sums[j, 0] / sums[j, 1]),
                draws=len(ci),
                ci95_pp=np.quantile(ci, [0.025, 0.975]).tolist() if len(ci) == 2000 else None,
                leave_one_out_range_pp=[float(loo.min()), float(loo.max())]
                if len(loo) == n
                else None,
            )
            if k in ("L", "D", "C", "J", "candidate_fp"):
                counter = Counter(
                    (candidate[2][i][a], reference[2][i][a])
                    for i in participating
                    if candidate[2][i][b]
                )
                row.update(candidate_only_event=counter[1, 0], reference_only_event=counter[0, 1])
            item["rates"][k] = row
        results[source] = item
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["baseline", "score"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--adapter", choices=["rules", "product", "product-raw", "opf", "gliner2"], default="rules"
    )
    parser.add_argument("--model", type=Path)
    parser.add_argument("--split", choices=["dev", "final"], default="dev")
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--final-lock", type=Path)
    args = parser.parse_args()
    if args.command == "baseline":
        if args.split != "dev":
            parser.error("development only")
        return project(args)
    if not args.predictions:
        parser.error("--predictions required")
    if args.split == "final":
        if not args.final_lock or not args.reference:
            parser.error("require --reference and --final-lock")
        frozen = json.loads(args.final_lock.read_text())
        for field, path in (
            ("challenger", args.predictions),
            ("reference", args.reference),
            ("scorer", Path(__file__)),
        ):
            if sha(path) != frozen[field + "_sha256"]:
                raise ValueError("final submission mismatch")
    path = frozen_file(args.data, args.split + ".jsonl")
    gold = {r["id"]: r for r in read(path)}
    if len(gold) != json.loads(EVIDENCE.read_text())["splits"][args.split]["rows"]:
        raise ValueError("gold size mismatch")
    candidate = measure(gold, args.predictions)
    report = dict(gold=sha(path), scorer=sha(Path(__file__)), candidate=candidate[0])
    if args.reference:
        reference = measure(gold, args.reference)
        report.update(reference=reference[0], paired=compare(gold, candidate, reference))
    save(args.output, report)
    for source, s in candidate[0]["sources"].items():
        print(source, s["counts"]["documents"], s["rates"]["L"], s["rates"]["B"])


if __name__ == "__main__":
    main()
