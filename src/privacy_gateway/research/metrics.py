"""Offline, annotation-relative span metrics; no model loading or policy inference.

Offsets are half-open Python Unicode code-point offsets. Invalid raw predictions count
as false positives and never cover text; duplicate predictions cannot earn extra TPs.
Explicit parse failures use zero effective predictions and stay in all denominators.
"""

import gzip
import hashlib
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .sources import TRAIN_LABELS

COUNT_KEYS = (
    "documents", "gold_spans", "predicted_spans", "exact_tp", "fully_covered_spans",
    "gold_chars", "covered_gold_chars", "predicted_chars", "extra_masked_chars",
    "non_gold_chars", "documents_with_uncovered_gold", "gold_documents",
    "annotated_negative_documents", "negative_false_positive_documents",
    "parse_failures", "format_failure_documents", "invalid_spans", "duplicate_spans",
    "submitted_spans",
)
METRIC_KEYS = (
    "exact_precision", "exact_recall", "exact_f1", "full_span_coverage",
    "gold_character_coverage", "document_any_uncovered_rate", "extra_masked_char_fraction",
    "annotated_negative_false_positive_document_rate", "parse_failure_rate",
)
LENGTH_BUCKETS = ((0, 256, "0-255"), (256, 1024, "256-1023"),
                  (1024, 4096, "1024-4095"), (4096, None, "4096+"))
SHARED_LABELS = ("PERSON", "CONTACT_EMAIL", "CONTACT_PHONE", "ADDRESS", "SECRET")
STUDY_LANGUAGES = ("en", "ru", "mixed")


def read_jsonl(path):
    """Read JSONL, optionally gzipped; reject malformed records with line context."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    rows = []
    with opener(path, "rt", encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{path}:{number}: invalid JSON: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{number}: expected a JSON object")
            rows.append(value)
    return rows


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _index(rows, kind):
    result = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
            raise ValueError(f"{kind}: every record needs a nonempty string id")
        if row["id"] in result:
            raise ValueError(f"{kind}: duplicate id {row['id']!r}")
        result[row["id"]] = row
    return result


def _span(span, text, labels):
    if not isinstance(span, dict):
        return None, "span must be an object"
    a, b, label = span.get("start"), span.get("end"), span.get("label")
    if type(a) is not int or type(b) is not int or not 0 <= a < b <= len(text):
        return None, "invalid half-open Unicode bounds"
    if not isinstance(label, str) or label not in labels:
        return None, "unsupported label"
    if "text" in span and span["text"] != text[a:b]:
        return None, "span text does not match Unicode slice"
    return (a, b, label), None


def _union(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def _length(intervals):
    return sum(end - start for start, end in intervals)


def _intersection_length(left, right):
    i = j = total = 0
    while i < len(left) and j < len(right):
        a, b = left[i]
        c, d = right[j]
        total += max(0, min(b, d) - max(a, c))
        if b <= d:
            i += 1
        else:
            j += 1
    return total


def _ratio(a, b):
    return a / b if b else None


def summarize(counts):
    """Micro metrics recomputed from additive counts; undefined ratios are null."""
    c = {key: counts.get(key, 0) for key in COUNT_KEYS}
    tp, predicted, gold = c["exact_tp"], c["predicted_spans"], c["gold_spans"]
    return {"counts": c, "metrics": {
        "exact_precision": _ratio(tp, predicted),
        "exact_recall": _ratio(tp, gold),
        "exact_f1": _ratio(2 * tp, predicted + gold),
        "full_span_coverage": _ratio(c["fully_covered_spans"], gold),
        "gold_character_coverage": _ratio(c["covered_gold_chars"], c["gold_chars"]),
        "document_any_uncovered_rate": _ratio(c["documents_with_uncovered_gold"], c["documents"]),
        "gold_document_any_uncovered_rate": _ratio(
            c["documents_with_uncovered_gold"], c["gold_documents"]),
        "extra_masked_char_fraction": _ratio(c["extra_masked_chars"], c["non_gold_chars"]),
        "annotated_negative_false_positive_document_rate": _ratio(
            c["negative_false_positive_documents"], c["annotated_negative_documents"]),
        "parse_failure_rate": _ratio(c["parse_failures"], c["documents"]),
        "format_failure_document_rate": _ratio(c["format_failure_documents"], c["documents"]),
    }}


def percentile(values, probability):
    """Linear interpolation at (n - 1) * probability (also used for bootstrap CIs)."""
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * probability
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def latency_summary(values, documents):
    return {"n": len(values), "missing": documents - len(values),
            "p50": percentile(values, .5), "p95": percentile(values, .95),
            "p99": percentile(values, .99), "max": max(values) if values else None,
            "unit": "ms", "quantile_method": "linear interpolation at (n-1)*p",
            "scope": "input measurements only; no hardware equivalence inferred"}


def _counts(gold, valid, predicted_count, text_length, parse_failure=False,
            invalid=0, duplicates=0, submitted=0, mask=None, all_gold=None):
    gold_union = _union((a, b) for a, b, _ in gold)
    mask = _union((a, b) for a, b, _ in valid) if mask is None else mask
    all_gold = gold_union if all_gold is None else all_gold
    covered = _intersection_length(gold_union, mask)
    negative = not gold
    return dict(zip(COUNT_KEYS, (
        1, len(gold), predicted_count, len(gold & valid),
        sum(_intersection_length([(a, b)], mask) == b - a for a, b, _ in gold),
        _length(gold_union), covered, _length(mask),
        _length(mask) - _intersection_length(mask, all_gold),
        text_length - _length(all_gold), int(covered < _length(gold_union)), int(bool(gold)),
        int(negative), int(negative and bool(valid)), int(parse_failure),
        int(parse_failure or invalid or duplicates), invalid, duplicates, submitted,
    ), strict=True))


def evaluate_predictions(gold_rows, prediction_rows, *, labels=None):
    """Evaluate every gold ID exactly once, returning (report, per-document records)."""
    labels = frozenset(TRAIN_LABELS if labels is None else labels)
    if not labels or any(not isinstance(label, str) or not label for label in labels):
        raise ValueError("labels must be nonempty strings")
    gold_index = _index(gold_rows, "gold")
    predictions = _index(prediction_rows, "predictions")
    if not gold_index:
        raise ValueError("gold dataset is empty")
    missing, extra = gold_index.keys() - predictions.keys(), predictions.keys() - gold_index.keys()
    if missing or extra:
        raise ValueError(f"prediction ID mismatch: missing={sorted(missing)!r}, extra={sorted(extra)!r}")
    aggregate = Counter()
    slices = {key: defaultdict(Counter) for key in ("language", "source", "label", "length")}
    times = {key: defaultdict(list) for key in ("language", "source", "length")}
    latency, documents = [], []
    annotation_scopes = Counter()
    for identifier in sorted(gold_index):
        row, prediction = gold_index[identifier], predictions[identifier]
        annotation_scopes[str(row.get("label_scope", "unspecified"))] += 1
        text = row.get("text")
        if not isinstance(text, str) or not isinstance(row.get("spans"), list):
            raise ValueError(f"gold {identifier}: text/string and spans/list required")
        for key in ("source", "language"):
            if not isinstance(row.get(key), str) or not row[key]:
                raise ValueError(f"gold {identifier}: nonempty {key} required")
        gold = set()
        for raw in row["spans"]:
            span, error = _span(raw, text, labels)
            if error or span in gold:
                raise ValueError(f"gold {identifier}: {error or 'duplicate span'}")
            gold.add(span)
        parse_error = prediction.get("parse_error")
        if parse_error is not None and not isinstance(parse_error, (str, bool)):
            raise ValueError(f"prediction {identifier}: parse_error must be string, bool or null")
        failed = bool(parse_error)
        raw_spans = prediction.get("spans")
        errors, valid, invalid, duplicates = [], set(), 0, 0
        label_raw_counts, label_invalid, label_duplicates = Counter(), Counter(), Counter()
        if not isinstance(raw_spans, list):
            if not failed:
                raise ValueError(f"prediction {identifier}: spans/list or explicit parse_error required")
            raw_spans = []
        for index, raw in enumerate(raw_spans):
            span, error = _span(raw, text, labels)
            label = raw.get("label") if isinstance(raw, dict) else None
            label = label if isinstance(label, str) and label in labels else "__INVALID__"
            label_raw_counts[label] += 1
            if error:
                invalid += 1
                label_invalid[label] += 1
                errors.append({"index": index, "error": error})
            elif span in valid:
                duplicates += 1
                label_duplicates[label] += 1
                errors.append({"index": index, "error": "duplicate span"})
            else:
                valid.add(span)
        if failed:
            valid.clear()
        counts = _counts(gold, valid, 0 if failed else len(raw_spans), len(text),
                         failed, invalid, duplicates, len(raw_spans))
        measured = prediction.get("latency_ms")
        if measured is not None and (type(measured) not in (int, float)
                                     or not math.isfinite(measured) or measured < 0):
            raise ValueError(f"prediction {identifier}: latency_ms must be finite and nonnegative")
        bucket = next(name for lo, hi, name in LENGTH_BUCKETS
                      if lo <= len(text) and (hi is None or len(text) < hi))
        aggregate.update(counts)
        for key, value in (("language", row["language"]), ("source", row["source"]),
                           ("length", bucket)):
            slices[key][value].update(counts)
            if measured is not None:
                times[key][value].append(measured)
        mask = _union((a, b) for a, b, _ in valid)
        gold_union = _union((a, b) for a, b, _ in gold)
        for label in sorted({s[2] for s in gold} | set(label_raw_counts)):
            label_gold = {s for s in gold if s[2] == label}
            label_valid = {s for s in valid if s[2] == label}
            label_counts = _counts(
                label_gold, label_valid, 0 if failed else label_raw_counts[label], len(text),
                failed, label_invalid[label], label_duplicates[label], label_raw_counts[label],
                mask=mask, all_gold=gold_union)
            slices["label"][label].update(label_counts)
        if measured is not None:
            latency.append(measured)
        documents.append({"id": identifier, "language": row["language"], "source": row["source"],
                          "group_id": row.get("group_id"), "scenario_id": row.get("scenario_id"),
                          "template_id": row.get("template_id"), "identity_group": row.get("identity_group"),
                          "scenario_family": row.get("scenario_family"),
                          "identity_component": row.get("identity_component"),
                          "label_scope": row.get("label_scope", "unspecified"),
                          "annotated_labels": row.get("annotated_labels"), "characters": len(text),
                          "length_bucket": bucket, "parse_error": parse_error,
                          "span_errors": errors, "latency_ms": measured, **summarize(counts)})
    report = {
        "schema_version": 1,
        "scope": "annotation-relative offline span evaluation; no semantic policy or utility claim",
        "offsets": "half-open Unicode code points; no normalization",
        "zero_denominator": "null; all-negative datasets do not imply perfect recall",
        "labels": sorted(labels),
        "annotation_scope_documents": dict(sorted(annotation_scopes.items())),
        "prediction_handling": {
            "invalid": "false positive; excluded from coverage",
            "duplicate": "extra false positive; one unique match at most",
            "parse_error": "zero effective predictions; document retained; submitted spans audited",
        },
        "annotation_caveat": "Unannotated characters are annotation-relative negatives only. "
                             "Partially annotated corpora cannot establish true overmasking or safety.",
        "label_slice_scope": "Documents containing that gold or submitted label only; coverage "
                             "uses all valid masks; extra chars are relative to all gold labels.",
        "overall": summarize(aggregate),
        "latency_ms": latency_summary(latency, len(documents)),
    }
    for key, values in slices.items():
        report["by_" + key] = {value: summarize(counts) for value, counts in sorted(values.items())}
        if key in times:
            for value, result in report["by_" + key].items():
                result["latency_ms"] = latency_summary(times[key][value], result["counts"]["documents"])
    report["macro_language"] = macro_language_metrics(slices["language"])
    return report, documents


def macro_language_metrics(counts_by_language):
    values = {language: summarize(counts_by_language.get(language, {}))["metrics"]
              for language in STUDY_LANGUAGES}
    metrics = {}
    for key in METRIC_KEYS:
        present = [values[language][key] for language in STUDY_LANGUAGES]
        metrics[key] = sum(present) / len(present) if all(x is not None for x in present) else None
    return {"languages": list(STUDY_LANGUAGES), "metrics": metrics,
            "documents": {language: counts_by_language.get(language, {}).get("documents", 0)
                          for language in STUDY_LANGUAGES},
            "definition": "Equal weight per EN/RU/mixed language; null if any required language metric is undefined. Not production-weighted."}


def evaluate_scoped_predictions(gold_rows, prediction_rows, *, scope="full", labels=None):
    if scope not in {"full", "shared", "native"}:
        raise ValueError("scope must be full, shared or native")
    if scope != "full" and labels is not None:
        raise ValueError("ontology overrides are supported only in full scope")
    full, full_docs = evaluate_predictions(gold_rows, prediction_rows, labels=labels)
    if scope == "full":
        full["comparison_scope"] = {"name": scope, "documents_retained": len(full_docs)}
        return full, full_docs
    projected_gold, projected_predictions = [], []
    fields, removed_gold, removed_prediction = Counter(), 0, 0
    for row in gold_rows:
        if scope == "shared":
            spans = [s for s in row["spans"] if s["label"] in SHARED_LABELS]
        else:
            intervals = sorted({(s["start"], s["end"]) for s in row["spans"]})
            spans = [{"start": a, "end": b, "label": "MASK"} for a, b in intervals]
        removed_gold += len(row["spans"]) - len(spans)
        projected_gold.append(dict(row, spans=spans))
    texts = {row["id"]: row["text"] for row in gold_rows}
    for row in prediction_rows:
        text = texts[row["id"]]
        field = "native_spans" if scope == "native" and "native_spans" in row else "spans"
        fields[field] += 1
        raw = row.get(field)
        if not isinstance(raw, list):
            if not row.get("parse_error"):
                raise ValueError(f"prediction {row['id']}: {field} must be a list")
            raw = []
        spans, seen = [], set()
        for item in raw:
            if scope == "shared":
                parsed, error = _span(item, text, frozenset(TRAIN_LABELS))
                if error or parsed[2] in SHARED_LABELS:
                    spans.append(item)
                else:
                    removed_prediction += 1
            else:
                label = item.get("label") if isinstance(item, dict) else None
                parsed, error = _span(item, text, {label} if isinstance(label, str) and label else set())
                if error:
                    spans.append(None)
                elif parsed[:2] not in seen:
                    spans.append({"start": parsed[0], "end": parsed[1], "label": "MASK"})
                    seen.add(parsed[:2])
                else:
                    removed_prediction += 1
        projected_predictions.append(dict(row, spans=spans))
    report, documents = evaluate_predictions(projected_gold, projected_predictions,
                                             labels=SHARED_LABELS if scope == "shared" else ["MASK"])
    report["comparison_scope"] = {
        "name": scope, "documents_retained": len(documents), "input_span_fields": dict(fields),
        "gold_annotations_removed_or_deduplicated": removed_gold,
        "predictions_removed_or_deduplicated": removed_prediction,
        "full_canonical_audit_counts": full["overall"]["counts"],
        "definition": ("Only five shared typed classes are projected; all document IDs and failures remain. Other classes are outside this panel; this is not whole-system privacy."
                       if scope == "shared" else
                       "Untyped geometry of all native masks against all annotated gold intervals; identical intervals deduplicated. Canonical spans are used only for records without native_spans. Exact scores are boundary diagnostics, not class accuracy."),
        "policy_caveat": "Public PERSON extraction and private-only redaction have different targets. Compare contextual policy only on declared required-mask gold."}
    return report, documents


def paired_cluster_bootstrap(baseline, candidate, *, replicates=2000, seed=42,
                             cluster_keys=("group_id", "scenario_id", "template_id", "identity_group",
                                           "scenario_family", "identity_component")):
    """Source-stratified resampling of whole connected clusters, paired across models.

    Shared group/scenario/template/identity identifiers join documents transitively. A cluster
    crossing sources is rejected rather than split into independent bootstrap units.
    Counts are summed before computing each metric: this is document-weighted, not
    the mean of per-cluster rates. Intervals describe test sampling, not seed variance.
    """
    if type(replicates) is not int or replicates < 1:
        raise ValueError("bootstrap replicates must be a positive integer")
    left, right = _index(baseline, "baseline"), _index(candidate, "candidate")
    if left.keys() != right.keys() or not left:
        raise ValueError("paired comparison requires identical nonempty document IDs")
    ids = sorted(left)
    parents = {identifier: identifier for identifier in ids}

    def root(identifier):
        while parents[identifier] != identifier:
            parents[identifier] = parents[parents[identifier]]
            identifier = parents[identifier]
        return identifier

    seen = {}
    for identifier in ids:
        a, b = left[identifier], right[identifier]
        for key in ("source", "language", "characters", *cluster_keys):
            if a.get(key) != b.get(key):
                raise ValueError(f"paired metadata mismatch for {identifier}: {key}")
        if not isinstance(a.get("group_id"), str) or not a["group_id"]:
            raise ValueError(f"paired bootstrap requires group_id for {identifier}")
        for key in cluster_keys:
            value = a.get(key)
            if value is None:
                continue
            if not isinstance(value, str) or not value:
                raise ValueError(f"invalid cluster field {key} for {identifier}")
            token = (key, value)
            if token in seen:
                parents[root(identifier)] = root(seen[token])
            else:
                seen[token] = identifier
    clusters = defaultdict(list)
    for identifier in ids:
        clusters[root(identifier)].append(identifier)
    strata = defaultdict(list)
    for members in clusters.values():
        sources = {left[identifier]["source"] for identifier in members}
        if len(sources) != 1:
            raise ValueError("cluster crosses source strata; cannot split a shared group for CI")
        counts_a, counts_b = Counter(), Counter()
        languages_a, languages_b = defaultdict(Counter), defaultdict(Counter)
        for identifier in members:
            counts_a.update(left[identifier]["counts"])
            counts_b.update(right[identifier]["counts"])
            languages_a[left[identifier]["language"]].update(left[identifier]["counts"])
            languages_b[right[identifier]["language"]].update(right[identifier]["counts"])
        strata[next(iter(sources))].append((counts_a, counts_b, languages_a, languages_b))
    total_a, total_b = Counter(), Counter()
    languages_a, languages_b = defaultdict(Counter), defaultdict(Counter)
    for identifier in ids:
        total_a.update(left[identifier]["counts"])
        total_b.update(right[identifier]["counts"])
        languages_a[left[identifier]["language"]].update(left[identifier]["counts"])
        languages_b[right[identifier]["language"]].update(right[identifier]["counts"])
    metrics_a, metrics_b = summarize(total_a)["metrics"], summarize(total_b)["metrics"]
    macro_a = macro_language_metrics(languages_a)["metrics"]
    macro_b = macro_language_metrics(languages_b)["metrics"]
    status = "ok" if all(len(values) >= 2 for values in strata.values()) else "insufficient_clusters"
    samples = {key: [] for key in METRIC_KEYS}
    macro_samples = {key: [] for key in METRIC_KEYS}
    if status == "ok":
        rng = random.Random(seed)
        for _ in range(replicates):
            draw_a, draw_b = Counter(), Counter()
            draw_languages_a, draw_languages_b = defaultdict(Counter), defaultdict(Counter)
            for source in sorted(strata):
                values = strata[source]
                for _ in values:
                    counts_a, counts_b, lang_a, lang_b = values[rng.randrange(len(values))]
                    draw_a.update(counts_a)
                    draw_b.update(counts_b)
                    for language, counts in lang_a.items():
                        draw_languages_a[language].update(counts)
                    for language, counts in lang_b.items():
                        draw_languages_b[language].update(counts)
            ma, mb = summarize(draw_a)["metrics"], summarize(draw_b)["metrics"]
            mla = macro_language_metrics(draw_languages_a)["metrics"]
            mlb = macro_language_metrics(draw_languages_b)["metrics"]
            for key in METRIC_KEYS:
                if ma[key] is not None and mb[key] is not None:
                    samples[key].append(mb[key] - ma[key])
                if mla[key] is not None and mlb[key] is not None:
                    macro_samples[key].append(mlb[key] - mla[key])
    contrasts = {}
    macro_contrasts = {}
    for key in METRIC_KEYS:
        a, b, values = metrics_a[key], metrics_b[key], samples[key]
        contrasts[key] = {"baseline": a, "candidate": b,
                          "candidate_minus_baseline": b - a if a is not None and b is not None else None,
                          "ci95": [percentile(values, .025), percentile(values, .975)]
                          if values else None, "defined_replicates": len(values),
                          "undefined_replicates": replicates - len(values) if status == "ok" else None}
        a, b, values = macro_a[key], macro_b[key], macro_samples[key]
        macro_contrasts[key] = {"baseline": a, "candidate": b,
                               "candidate_minus_baseline": b - a if a is not None and b is not None else None,
                               "ci95": [percentile(values, .025), percentile(values, .975)] if values else None,
                               "defined_replicates": len(values),
                               "undefined_replicates": replicates - len(values) if status == "ok" else None}
    return {"method": "paired source-stratified cluster percentile bootstrap",
            "status": status, "confidence": .95, "seed": seed, "replicates": replicates,
            "few_cluster_warning": any(len(values) < 20 for values in strata.values()),
            "cluster_keys": list(cluster_keys), "clusters": len(clusters), "documents": len(ids),
            "clusters_by_source": {key: len(value) for key, value in sorted(strata.items())},
            "cluster_sizes": sorted(len(value) for value in clusters.values()),
            "denominators": {"baseline": dict(total_a), "candidate": dict(total_b)},
            "interpretation": "Sampling uncertainty only; clustered documents never split. "
                              "Few clusters yield unstable intervals; one-cluster strata suppress CIs. "
                              "No multiplicity correction or training-seed inference.",
            "contrasts": contrasts, "macro_language_contrasts": macro_contrasts,
            "macro_language_definition": "Equal EN/RU/mixed weights using the same connected-cluster draws; undefined if any language metric is undefined."}


def plot_output_paths(directory):
    """Reserve every possible figure path, even when undefined metrics omit a panel."""
    directory = Path(directory)
    return [directory / "plot-data.json", *(
        directory / f"{stem}.{suffix}"
        for stem in ("leakage-vs-extra-masking", "length-vs-coverage")
        for suffix in ("svg", "pdf", "png")
    )]


def validate_output_paths(paths, inputs=()):
    """Refuse aliases, existing outputs and output/input collisions before writing.

    macOS's system /tmp and /var aliases are accepted; user-created symlinks in
    output paths are not. Exclusive creation at write time also prevents a later
    file or symlink from being overwritten after this preflight.
    """
    paths = [Path(path).absolute() for path in paths]
    resolved_inputs = {Path(path).resolve() for path in inputs}
    resolved = [path.resolve() for path in paths]
    if len(set(resolved)) != len(paths):
        raise ValueError("output paths must be distinct, including every reserved figure path")
    if any(path in resolved_inputs for path in resolved):
        raise ValueError("output paths must not overwrite input files")
    for path in resolved:
        if any(other in path.parents for other in resolved if other != path):
            raise ValueError("output file paths must not contain other output paths")
    for path in paths:
        for component in (path, *path.parents):
            system_alias = (sys.platform == "darwin"
                            and str(component) in ("/tmp", "/var")
                            and str(component.resolve()) == "/private" + str(component))
            if component.is_symlink() and not system_alias:
                raise ValueError(f"output path contains a symbolic link: {component}")
        if path.exists():
            raise ValueError(f"output already exists: {path}; choose a new output location")
        for parent in path.parents:
            if parent.exists() and not parent.is_dir():
                raise ValueError(f"output parent is not a directory: {parent}")


def write_plots(directory, reports):
    """Optional matplotlib figures from measured report values, plus exact plot data.

    This is not a benchmark runner. Calling it with unit fixtures yields fixture
    charts only. Latency is not compared here because hardware provenance is absent.
    """
    validate_output_paths(plot_output_paths(directory))
    try:
        import matplotlib
        matplotlib.use("Agg")
        matplotlib.rcParams["svg.hashsalt"] = "privacy-gateway-offline-metrics-v1"
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ValueError("Plotting requires the separate optional matplotlib environment; "
                         "omit --plots-dir to compute metrics with the standard library") from exc
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    plot_data = {"scope": "annotation-relative measured input records only",
                 "matplotlib_version": matplotlib.__version__, "tradeoff": [], "length": []}
    for name, report in reports.items():
        metrics, counts = report["overall"]["metrics"], report["overall"]["counts"]
        plot_data["tradeoff"].append({
            "model": name, "documents": counts["documents"],
            "extra_masked_char_fraction": metrics["extra_masked_char_fraction"],
            "document_any_uncovered_rate": metrics["document_any_uncovered_rate"],
            "non_gold_chars": counts["non_gold_chars"],
        })
        for bucket, result in report["by_length"].items():
            plot_data["length"].append({"model": name, "bucket": bucket,
                                        "documents": result["counts"]["documents"],
                                        "gold_spans": result["counts"]["gold_spans"],
                                        "full_span_coverage": result["metrics"]["full_span_coverage"]})
    data_path = directory / "plot-data.json"
    with data_path.open("x", encoding="utf-8") as destination:
        destination.write(json.dumps(plot_data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    written = [str(data_path)]
    colors = {name: color for name, color in zip(reports, ("#006d77", "#c74a22"), strict=False)}

    def save(figure, stem):
        figure.tight_layout()
        for suffix in ("svg", "pdf", "png"):
            path = directory / (stem + "." + suffix)
            metadata = {"Creator": "privacy_gateway.research.metrics"}
            if suffix == "svg":
                metadata["Date"] = None
            elif suffix == "pdf":
                metadata.update(CreationDate=None, ModDate=None)
            with path.open("xb") as destination:
                figure.savefig(destination, format=suffix, dpi=180,
                               metadata=metadata if suffix != "png" else None)
            written.append(str(path))
        plt.close(figure)

    points = [row for row in plot_data["tradeoff"]
              if row["extra_masked_char_fraction"] is not None
              and row["document_any_uncovered_rate"] is not None]
    if points:
        figure, axis = plt.subplots(figsize=(8, 5))
        for row in points:
            axis.scatter(row["extra_masked_char_fraction"], row["document_any_uncovered_rate"],
                         s=80, color=colors[row["model"]],
                         label=f'{row["model"]} (documents={row["documents"]})')
        axis.set(xlabel="Extra masked / non-gold characters",
                 ylabel="Documents with uncovered gold / all documents",
                 title="Annotation-relative masking tradeoff", xlim=(-.02, 1.02), ylim=(-.02, 1.02))
        axis.grid(alpha=.2)
        axis.legend(loc="best")
        save(figure, "leakage-vs-extra-masking")
    points = [row for row in plot_data["length"] if row["full_span_coverage"] is not None]
    if points:
        figure, axis = plt.subplots(figsize=(9, 5))
        buckets = [name for _, _, name in LENGTH_BUCKETS]
        for model in reports:
            values = [row for row in points if row["model"] == model]
            for row in values:
                x = buckets.index(row["bucket"])
                axis.scatter(x, row["full_span_coverage"], s=60, color=colors[model])
                axis.annotate(f'n={row["documents"]}, spans={row["gold_spans"]}',
                              (x, row["full_span_coverage"]), xytext=(3, 6),
                              textcoords="offset points", fontsize=8)
            if values:
                axis.scatter([], [], color=colors[model], label=model)
        axis.set(xlabel="Input length (Unicode code points)",
                 ylabel="Fully covered gold spans / gold spans",
                 title="Coverage by input length", ylim=(-.02, 1.08))
        axis.set_xticks(range(len(buckets)), buckets)
        axis.grid(alpha=.2)
        axis.legend(loc="best")
        save(figure, "length-vs-coverage")
    return written
