"""Frozen-source preparation and fail-closed audits for the research-v1 corpus."""

import ast
import html
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from ..assets import sha256
from .data import read_rows, write_rows
from .sources import SOURCES
from .synthetic import CONTEXTS, LABELS, NEGATIVES, REVISION, digest, generate, normalized

LOCK = Path(__file__).resolve().parents[3] / "research/data-sources.lock.json"
SCHEMA_VERSION = 1
OUT_OF_SCOPE = {"date", "date_of_birth", "date_time", "time", "city", "state",
                "country", "coordinate", "url"}
SYSTEM = (
    "Find every occurrence of the specified private entity classes in the supplied text. "
    "Return only a JSON array of objects with integer start, integer end and label. "
    "Offsets are zero-based Unicode code-point offsets into the original text; end is exclusive. "
    "Do not normalize or rewrite the text. Return [] when no target entity is present. "
    "Allowed labels: " + ", ".join(LABELS) + ". "
    "Dates, public URLs, public geography and general health attributes are outside this ontology."
)


def json_file(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def validate_row(row):
    required = {"id", "text", "spans", "language", "source", "source_revision", "license",
                "source_split", "group_id", "text_hash", "annotation", "annotated_labels",
                "label_scope", "scenario_family", "identity_group", "split"}
    if not required <= row.keys():
        raise ValueError("missing_canonical_fields")
    if row["split"] not in {"train", "dev"} or row["source_split"] == "test":
        raise ValueError("forbidden_split")
    text = row["text"]
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty_text")
    if row["text_hash"] != digest(normalized(text)):
        raise ValueError("text_hash_mismatch")
    allowed = row["annotated_labels"]
    if not isinstance(allowed, list) or not allowed or not set(allowed) <= set(LABELS):
        raise ValueError("invalid_annotation_scope")
    if row["label_scope"] == "all_target_labels" and set(allowed) != set(LABELS):
        raise ValueError("partial_labels_as_full_supervision")
    if row["label_scope"] not in {"all_target_labels", "partial_target_labels"}:
        raise ValueError("invalid_label_scope")
    if row["source"] == SOURCES["ru"]["repo_id"] and (
        row["label_scope"] != "partial_target_labels" or set(allowed) != {"PERSON", "ADDRESS"}
    ):
        raise ValueError("alrosait_requires_partial_supervision")
    previous = 0
    for span in row["spans"]:
        start, end = span.get("start"), span.get("end")
        if type(start) is not int or type(end) is not int:
            raise ValueError("non_integer_offset")
        if not previous <= start < end <= len(text):
            raise ValueError("invalid_or_overlapping_span")
        if span.get("text") != text[start:end] or span.get("label") not in allowed:
            raise ValueError("span_text_or_label_mismatch")
        previous = end
    return row


def masked_text(row):
    text = row["text"]
    for span in reversed(row["spans"]):
        text = text[:span["start"]] + "<ENTITY>" + text[span["end"]:]
    return unicodedata.normalize("NFKC", normalized(text))


def masked_key(row):
    return digest(re.sub(r"\d+", "0", masked_text(row)))


def keys(row):
    return {"exact": digest(row["text"]), "normalized": digest(unicodedata.normalize(
        "NFKC", normalized(row["text"]))),
            "entity_masked": masked_key(row), "source_group": row["group_id"]}


def signature(row):
    return tuple((s["start"], s["end"], s["label"]) for s in row["spans"])


def gold(row):
    return [{k: span[k] for k in ("start", "end", "label")} for span in row["spans"]]


def decoder(row, grpo=False):
    prompt = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": row["text"]}]
    result = {"id": row["id"], "text": row["text"], "gold_spans": gold(row)}
    result.update({name: row[name] for name in (
        "language", "source", "source_revision", "group_id", "scenario_family", "identity_group",
        "label_scope", "annotated_labels", "split", "text_hash", "annotation")})
    if grpo:
        result["prompt"] = prompt
    else:
        result["messages"] = prompt + [{"role": "assistant", "content": json.dumps(
            gold(row), ensure_ascii=False, separators=(",", ":"))}]
    return result


def source_audit(root, lock_path=LOCK):
    lock = json.loads(Path(lock_path).read_text())
    actual = json.loads((root / "sources.lock.json").read_text())
    evidence = {"sources": {}, "frozen_splits": {}, "all_hashes_verified": True}
    for name, expected in lock["legacy_sources"].items():
        actual_source = actual["sources"][name]
        for field in ("repo_id", "revision", "license"):
            if actual_source[field] != expected[field]:
                raise ValueError("source_pin_mismatch:" + name + ":" + field)
        checked = []
        for file in expected["files"]:
            path = root / file["path"]
            if sha256(path) != file["sha256"]:
                raise ValueError("raw_checksum_mismatch:" + file["path"])
            checked.append({"path": file["path"], "sha256": file["sha256"],
                            "bytes": path.stat().st_size})
        evidence["sources"][name] = {"repo_id": expected["repo_id"],
                                      "revision": expected["revision"],
                                      "license": expected["license"], "files": checked}
    prepared = json.loads((root / "prepared/manifest.json").read_text())
    for split, expected in lock["legacy_prepared"].items():
        file = root / expected["path"]
        if prepared["splits"][split]["sha256"] != expected["sha256"]:
            raise ValueError("frozen_manifest_mismatch:" + split)
        if sha256(file) != expected["sha256"]:
            raise ValueError("frozen_checksum_mismatch:" + split)
        count = sum(1 for _ in read_rows(file))
        if count != expected["rows"]:
            raise ValueError("frozen_count_mismatch:" + split)
        evidence["frozen_splits"][split] = {**expected, "purpose": (
            "duplicate_exclusion_only" if split in {"calibration", "public_eval"}
            else "frozen_membership_input")}
    evidence["source_lock_sha256"] = sha256(Path(lock_path))
    return evidence


def enrich_legacy(row):
    row = dict(row)
    partial = row["source"] == SOURCES["ru"]["repo_id"]
    row.update(annotated_labels=["PERSON", "ADDRESS"] if partial else list(LABELS),
               label_scope="partial_target_labels" if partial else "all_target_labels",
               scenario_family=row["group_id"], identity_group=None, human_reviewed=False)
    return validate_row(row)


def filtered(candidates, exclusions, forbidden=None):
    """Dev wins over train; an excluded row never changes its frozen membership."""
    annotation_buckets = defaultdict(set)
    for row in candidates:
        try:
            validate_row(row)
        except ValueError:
            continue
        annotation_buckets[digest(row["text"])].add(signature(row))
    conflicts = {key for key, signatures in annotation_buckets.items() if len(signatures) > 1}
    seen = {name: {} for name in ("exact", "normalized", "entity_masked", "source_group")}
    identities, families, annotations, ids, accepted = {}, {}, {}, set(), []
    for row in sorted(candidates, key=lambda x: (x["split"] != "dev", x["id"])):
        reason = None
        try:
            validate_row(row)
        except ValueError as exc:
            reason = str(exc)
        row_keys = keys(row) if reason is None else {}
        if row["id"] in ids:
            reason = "duplicate_id"
        for kind, value in row_keys.items():
            if forbidden and value in forbidden[kind]:
                reason = "protected_split_" + kind
                break
            previous = seen[kind].get(value)
            if previous and (kind in {"exact", "normalized"} or previous != row["split"]):
                reason = ("duplicate_" if previous == row["split"] else "cross_split_") + kind
                break
        if row_keys.get("exact") in annotations and annotations[row_keys["exact"]] != signature(row):
            reason = "conflicting_duplicate_annotations"
        if row["source"] == "local-fictional-v2":
            for name, mapping in (("identity_group", identities), ("scenario_family", families)):
                value = row[name]
                if value in mapping and mapping[value] != row["split"]:
                    reason = "cross_split_" + name
        if row_keys.get("exact") in conflicts:
            reason = "conflicting_duplicate_annotations"
        if reason:
            exclusions.append({"id": row["id"], "source": row["source"],
                               "split": row["split"], "reason": reason})
            continue
        accepted.append(row)
        ids.add(row["id"])
        annotations[row_keys["exact"]] = signature(row)
        for kind, value in row_keys.items():
            seen[kind][value] = row["split"]
        if row["source"] == "local-fictional-v2":
            identities[row["identity_group"]] = row["split"]
            families[row["scenario_family"]] = row["split"]
    return sorted(accepted, key=lambda x: x["id"])


def statistics(rows):
    return {"rows": len(rows), "groups": len({r["group_id"] for r in rows}),
            "languages": dict(Counter(r["language"] for r in rows)),
            "sources": dict(Counter(r["source"] for r in rows)),
            "labels": dict(Counter(s["label"] for r in rows for s in r["spans"])),
            "negative_rows": sum(not r["spans"] for r in rows),
            "domains": dict(Counter(r["domain"] for r in rows if "domain" in r)),
            "document_formats": dict(Counter(r["document_format"] for r in rows
                                              if "document_format" in r)),
            "source_locales": dict(Counter(r["source_locale"] for r in rows if "source_locale" in r)),
            "by_source_language_split": {
                "|".join(key): {"rows": len(values), "labels": dict(Counter(
                    s["label"] for r in values for s in r["spans"]))}
                for key, values in grouped(rows, lambda r: (r["source"], r["language"], r["split"])).items()
            }}


def grouped(rows, key):
    result = defaultdict(list)
    for row in rows:
        result[key(row)].append(row)
    return result


def balanced_subsets(rows, sizes=(1000, 5000, 20000), seed=42):
    """Nested group-preserving prefixes; caps may undershoot by a whole group."""
    groups = grouped(rows, lambda r: r["group_id"])
    buckets = grouped(list(groups), lambda group: (groups[group][0]["source"],
                                                  groups[group][0]["language"]))
    for bucket in buckets.values():
        bucket.sort(key=lambda g: digest(f"{seed}:subset:{g}"), reverse=True)
    counts = Counter()
    order = []
    while any(buckets.values()):
        active = [key for key, values in buckets.items() if values]
        key = min(active, key=lambda k: (counts[k], k))
        group = buckets[key].pop()
        order.append(groups[group])
        counts[key] += len(groups[group])
    output = {}
    for size in sizes:
        chosen = []
        for group in order:
            if len(chosen) + len(group) > size:
                break
            chosen.extend(group)
        output[size] = chosen
    return output


def near_duplicate_report(rows, per_stratum=150, candidate_cap=100000):
    """Bounded lexical screen, explicitly not a semantic deduplication certificate."""
    buckets = grouped(rows, lambda r: (r["split"], r["source"], r["language"]))
    sample = []
    for group in buckets.values():
        sample.extend(sorted(group, key=lambda r: digest(r["id"]))[:per_stratum])
    shingles, inverted, pairs = {}, defaultdict(list), []
    checked = 0
    for row in sorted(sample, key=lambda r: (r["split"] != "train", r["id"])):
        words = re.findall(r"\w+", masked_text(row))
        grams = {" ".join(words[i:i + 5]) for i in range(max(0, len(words) - 4))}
        if not grams:
            continue
        signatures = sorted(digest(g)[:16] for g in grams)[:8]
        candidates = set()
        for sig in signatures:
            candidates.update(inverted[(row["language"], sig)])
        if row["split"] == "dev":
            for other in sorted(candidates):
                if checked >= candidate_cap:
                    break
                checked += 1
                union = grams | shingles[other]
                score = len(grams & shingles[other]) / len(union)
                if score >= 0.85:
                    pairs.append({"train_id": other, "dev_id": row["id"],
                                  "jaccard_5gram": round(score, 6)})
        else:
            shingles[row["id"]] = grams
            for sig in signatures:
                inverted[(row["language"], sig)].append(row["id"])
    return {"method": "entity-masked deterministic per split/source/language sample; eight minimum 5-gram hashes; Jaccard>=0.85",
            "sampled_rows": len(sample), "per_stratum_cap": per_stratum,
            "candidate_pairs_checked": checked, "candidate_pair_cap": candidate_cap,
            "flagged_pairs": pairs,
            "limitations": "Bounded lexical screening only; unsampled and semantically paraphrased duplicates remain possible. Flagged rows require human review; no quality claim follows."}


def review_length_bin(row):
    length = len(row["text"])
    return "short" if length < 160 else "medium" if length < 320 else "long" if length < 640 else "extended"


def write_review(output, rows, limit=150):
    selected, covered, selected_ids = [], set(), set()
    ordered = sorted(rows, key=lambda r: (r["split"] != "dev", digest(r["id"])))
    for include_length in (False, True):
        for row in ordered:
            categories = {(row["source"], row["language"],
                           review_length_bin(row) if include_length else "all_lengths", label)
                          for label in {s["label"] for s in row["spans"]} or {"NEGATIVE"}}
            if categories - covered and len(selected) < limit:
                if row["id"] not in selected_ids:
                    selected.append(row)
                    selected_ids.add(row["id"])
                covered.update(categories)
    # Fill remaining slots by source/language/length strata, with dev first.
    for split in ("dev", "train"):
        buckets = grouped([r for r in ordered if r["split"] == split and r["id"] not in selected_ids],
                          lambda r: (r["source"], r["language"], review_length_bin(r)))
        while len(selected) < limit and any(buckets.values()):
            for key in sorted(buckets):
                if buckets[key] and len(selected) < limit:
                    row = buckets[key].pop(0)
                    selected.append(row)
                    selected_ids.add(row["id"])
    write_rows(output / "review/samples.jsonl.gz", selected)
    parts = ["<!doctype html><meta charset='utf-8'><title>Local Privacy review</title>",
             "<style>body{max-width:1000px;margin:2em auto;font:16px sans-serif}pre{white-space:pre-wrap;overflow-wrap:anywhere}article{border-top:1px solid #999;padding:1em}</style>",
             "<h1>Unreviewed fictional/public synthetic examples</h1><p>Human review is pending. Programmatic or upstream silver labels; not human gold. Dev examples are preferred across source, language, label and length strata. Offsets are Unicode code points. No private user documents are included.</p>"]
    for row in selected:
        parts.append("<article><h2>" + html.escape(row["id"]) + "</h2><p>" +
                     html.escape(f'{row["source"]} / {row["language"]} / {row["split"]} / '
                                 f'{row["label_scope"]}: {", ".join(row["annotated_labels"])}') +
                     "</p><pre>" + html.escape(row["text"]) + "</pre><pre>" +
                     html.escape(json.dumps({"spans": row["spans"], "annotation_repairs":
                                            row.get("annotation_repairs", [])},
                                           ensure_ascii=False)) + "</pre></article>")
    (output / "review/index.html").write_text("\n".join(parts), encoding="utf-8")
    return len(selected)


def nemotron_rows(path, lock, exclusions, counters):
    import pyarrow.parquet as parquet

    pin = lock["optional_nemotron"]
    if sha256(path) != pin["sha256"]:
        raise ValueError("nemotron_checksum_mismatch")
    if parquet.ParquetFile(path).metadata.num_rows != pin["rows"]:
        raise ValueError("nemotron_row_count_mismatch")
    mapping = pin["label_map"]
    for index, row in enumerate(parquet.read_table(path).to_pylist()):
        uid, text = str(row["uid"]), row["text"]
        identifier = f"nemotron:{index}:{digest(text)[:16]}"
        group = digest("nemotron-uid:" + uid)
        split = "dev" if int(group[:8], 16) % 10 == 0 else "train"
        try:
            raw = row["spans"]
            if isinstance(raw, str):
                try:
                    raw = json.loads(raw)
                except ValueError:
                    raw = ast.literal_eval(raw)
            spans, original_intervals, repairs = [], [], []
            for span_index, span in enumerate(raw):
                label = span.get("label", span.get("type"))
                if label not in mapping:
                    raise ValueError("nemotron_unmapped_label:" + str(label))
                start, end = span["start"], span["end"]
                if isinstance(start, str) and start.isdecimal():
                    repairs.append({"span_index": span_index, "field": "start",
                                    "source_value": start, "reason": "numeric_string_offset"})
                    start = int(start)
                    counters["numeric_string_offset_repairs"] += 1
                if isinstance(end, str) and end.isdecimal():
                    repairs.append({"span_index": span_index, "field": "end",
                                    "source_value": end, "reason": "numeric_string_offset"})
                    end = int(end)
                    counters["numeric_string_offset_repairs"] += 1
                if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
                    raise ValueError("nemotron_invalid_offset")
                original_intervals.append((start, end))
                value = span.get("text", span.get("value"))
                original = text[start:end]
                if value != original:
                    if isinstance(value, str) and value.casefold() == original.casefold():
                        counters["case_equivalent_value_repairs"] += 1
                        repairs.append({"span_index": span_index, "field": "text",
                                        "source_value": value, "original_slice": original,
                                        "reason": "case_equivalent_value"})
                    elif isinstance(value, (int, float)) and not isinstance(value, bool) and str(value) == original:
                        counters["numeric_string_value_repairs"] += 1
                        repairs.append({"span_index": span_index, "field": "text",
                                        "source_value": value, "original_slice": original,
                                        "reason": "numeric_string_value"})
                    else:
                        raise ValueError("nemotron_offset_text_mismatch")
                if mapping[label] is None:
                    counters["out_of_scope:" + label] += 1
                    continue
                spans.append({"start": start, "end": end, "label": mapping[label], "text": original})
            previous = 0
            for start, end in sorted(original_intervals):
                if start < previous:
                    raise ValueError("nemotron_overlapping_original_annotations")
                previous = end
            spans = sorted(spans, key=lambda s: (s["start"], s["end"], s["label"]))
            result = {"id": identifier, "text": text, "spans": spans,
                      "language": "en", "source_locale": row.get("locale"),
                      "domain": row.get("domain"), "document_format": row.get("document_format"),
                      "source": pin["repo_id"], "source_revision": pin["revision"],
                      "license": pin["license"], "source_split": "train", "split": split,
                      "group_id": group, "text_hash": digest(normalized(text)),
                      "annotation": "upstream_synthetic_explicit_offsets_not_human_gold",
                      "annotated_labels": list(LABELS), "label_scope": "all_target_labels",
                      "scenario_family": group, "identity_group": group, "human_reviewed": False,
                      "annotation_repairs": repairs}
            yield validate_row(result)
        except (ValueError, KeyError, TypeError, SyntaxError) as exc:
            exclusions.append({"id": identifier, "source": pin["repo_id"], "split": split,
                               "reason": str(exc)})


def prepare(legacy_data, output, seed=42, nvidia_parquet=None, lock_path=LOCK,
            per_template=10):
    root, output = Path(legacy_data), Path(output)
    if output.exists():
        raise ValueError("output_must_be_new")
    provenance = source_audit(root, lock_path)
    code_root = Path(__file__).resolve().parents[3]
    provenance["preparation_code_sha256"] = {
        name: sha256(code_root / name) for name in (
            "src/privacy_gateway/research/corpus.py", "src/privacy_gateway/research/synthetic.py",
            "scripts/prepare_training_data.py")}
    provenance["generator"] = {"seed": seed, "per_template": per_template,
                               "source_revision": REVISION, "positive_base_contexts": len(CONTEXTS),
                               "negative_base_contexts": len(NEGATIVES),
                               "negative_variants_multiplier": 6,
                               "identity_pool": "family_specific_before_generation"}
    lock = json.loads(Path(lock_path).read_text())
    forbidden = {name: set() for name in ("exact", "normalized", "entity_masked", "source_group")}
    for split in ("calibration", "public_eval"):
        for row in read_rows(root / f"prepared/{split}.jsonl.gz"):
            for kind, value in keys(row).items():
                forbidden[kind].add(value)
    candidates, auxiliary, exclusions = [], [], []
    for split in ("train", "dev"):
        for original in read_rows(root / f"prepared/{split}.jsonl.gz"):
            source = original["source"]
            if source not in {SOURCES["en"]["repo_id"], SOURCES["ru"]["repo_id"]}:
                exclusions.append({"id": original["id"], "source": source, "split": split,
                                   "reason": "legacy_templates_replaced"})
                continue
            unknown = set(original.get("ignored_labels", {})) - OUT_OF_SCOPE
            if unknown:
                exclusions.append({"id": original["id"], "source": source, "split": split,
                                   "reason": "unmapped_target_labels:" + ",".join(sorted(unknown))})
                continue
            try:
                row = enrich_legacy(original)
                if row["split"] != split:
                    raise ValueError("frozen_membership_mismatch")
            except ValueError as exc:
                exclusions.append({"id": original["id"], "source": source, "split": split,
                                   "reason": str(exc)})
                continue
            (auxiliary if source == SOURCES["ru"]["repo_id"] else candidates).append(row)
    candidates.extend(generate(seed, per_template))
    core = filtered(candidates, exclusions, forbidden)
    auxiliary = filtered(auxiliary, exclusions, forbidden)
    output.mkdir(parents=True)
    manifest = {"schema_version": SCHEMA_VERSION, "seed": seed, "labels": list(LABELS),
                "files": {}, "contains_final_holdout": False,
                "exported_splits": ["train", "dev"], "human_review_status": "pending",
                "label_scope": "ten target classes, not all PII; public synthetic silver labels",
                "provenance": provenance, "quality": {}}

    def save(relative, rows, split, format_name):
        path = output / relative
        write_rows(path, rows)
        manifest["files"][relative] = {"sha256": sha256(path), "rows": len(rows),
                                       "split": split, "format": format_name}

    for split in ("train", "dev"):
        rows = [r for r in core if r["split"] == split]
        save(f"canonical/{split}.jsonl.gz", rows, split, "canonical")
        save(f"qwen/{split}.jsonl.gz", [decoder(r) for r in rows], split, "qwen_sft")
        save(f"grpo/{split}.jsonl.gz", [decoder(r, True) for r in rows], split, "grpo_metadata")
        save(f"auxiliary/alrosait-{split}.jsonl.gz", [r for r in auxiliary if r["split"] == split],
             split, "canonical_partial_labels")
        manifest["quality"][split] = statistics(rows)
    for size, rows in balanced_subsets([r for r in core if r["split"] == "train"], seed=seed).items():
        save(f"subsets/core-{size}.jsonl.gz", rows, "train", "canonical_subset")
    review_rows = core + auxiliary
    if nvidia_parquet:
        counters = Counter()
        rows = filtered(list(nemotron_rows(Path(nvidia_parquet), lock, exclusions, counters)),
                        exclusions, forbidden)
        # Also screen ablation against every core record; keep it separate regardless.
        core_keys = {name: {keys(r)[name] for r in core} for name in forbidden}
        rows = filtered(rows, exclusions, core_keys)
        for split in ("train", "dev"):
            part = [r for r in rows if r["split"] == split]
            save(f"ablation/nemotron-{split}.jsonl.gz", part, split, "canonical_nemotron_ablation")
        manifest["quality"]["nemotron"] = {**statistics(rows), "repairs": dict(counters)}
        manifest["provenance"]["optional_nemotron"] = lock["optional_nemotron"]
        review_rows.extend(rows)
    manifest["quality"]["synthetic"] = statistics([r for r in core if r["source"] == "local-fictional-v2"])
    manifest["quality"]["near_duplicates"] = near_duplicate_report(core)
    pairs = manifest["quality"]["near_duplicates"]["flagged_pairs"]
    save("reports/near-duplicate-review.jsonl.gz", pairs, "train_dev_review", "near_duplicate_review")
    manifest["quality"]["near_duplicate_review_status"] = (
        "required_before_training" if pairs else "no_pairs_found_in_bounded_screen")
    manifest["quality"]["exclusions"] = dict(Counter(e["reason"] for e in exclusions))
    save("reports/exclusions.jsonl.gz", exclusions, "none", "exclusion_log")
    samples = write_review(output, review_rows)
    manifest["files"]["review/samples.jsonl.gz"] = {
        "sha256": sha256(output / "review/samples.jsonl.gz"), "rows": samples,
        "split": "train_dev_review", "format": "canonical_review"}
    manifest["files"]["review/index.html"] = {
        "sha256": sha256(output / "review/index.html"), "rows": samples,
        "split": "train_dev_review", "format": "html_review"}
    manifest["quality"]["limitations"] = [
        "No human-gold claims; human review is pending.",
        "Frozen Gretel annotations propagate upstream strings to all exact occurrences.",
        "Legacy identity pools are unknown; only new synthetic identities are split-disjoint.",
        "Synthetic identities are family-specific; common names may still collide with external corpora.",
        "Finite, explicitly prompted synthetic contexts have strong field cues and do not establish real-world Russian quality.",
        "The core does not establish long-context or long-entity robustness; width-12 path compatibility is not a long-path quality result.",
        "Exact, normalized and entity-masked exclusions do not certify semantic independence.",
        "Alrosait is two-label auxiliary only, never full-class negative supervision.",
        "Nemotron, when present, is a separate English ablation with its own license."]
    json_file(output / "manifest.json", manifest)
    result = audit(output)
    json_file(output / "reports/audit.json", result)
    return {"output": str(output), "audit": result, "quality": manifest["quality"]}


def audit(output):
    output = Path(output)
    manifest = json.loads((output / "manifest.json").read_text())
    if manifest.get("schema_version") != 1 or manifest.get("labels") != list(LABELS):
        raise ValueError("manifest_schema_or_labels")
    if manifest.get("contains_final_holdout") is not False:
        raise ValueError("holdout_export_forbidden")
    loaded = {}
    for relative, entry in manifest["files"].items():
        path = output / relative
        if Path(relative).is_absolute() or ".." in Path(relative).parts:
            raise ValueError("unsafe_manifest_path")
        if sha256(path) != entry["sha256"]:
            raise ValueError("file_checksum_mismatch:" + relative)
        if entry["format"] == "html_review":
            continue
        rows = list(read_rows(path))
        if len(rows) != entry["rows"]:
            raise ValueError("file_row_count_mismatch:" + relative)
        loaded[relative] = rows
        if entry["format"].startswith("canonical"):
            for row in rows:
                validate_row(row)
                if entry["split"] in {"train", "dev"} and row["split"] != entry["split"]:
                    raise ValueError("file_split_mismatch")
                if relative.startswith(("canonical/", "subsets/")) and row["label_scope"] != "all_target_labels":
                    raise ValueError("partial_labels_in_core")
    core = loaded["canonical/train.jsonl.gz"] + loaded["canonical/dev.jsonl.gz"]
    exclusions = []
    accepted = filtered(core, exclusions)
    if len(accepted) != len(core):
        raise ValueError("core_duplicate_or_leak:" + exclusions[0]["reason"])
    for prefix in ("auxiliary/alrosait-", "ablation/nemotron-"):
        rows = loaded.get(prefix + "train.jsonl.gz", []) + loaded.get(prefix + "dev.jsonl.gz", [])
        issues = []
        if len(filtered(rows, issues)) != len(rows):
            raise ValueError("auxiliary_or_ablation_leak:" + issues[0]["reason"])
    entity_splits, entity_families, identity_families = {}, {}, {}
    for row in core:
        if row["source"] != "local-fictional-v2":
            continue
        family = identity_families.setdefault(row["identity_group"], row["scenario_family"])
        if family != row["scenario_family"]:
            raise ValueError("synthetic_identity_group_cross_family")
        for span in row["spans"]:
            key = (span["label"], normalized(span["text"]))
            previous_split = entity_splits.setdefault(key, row["split"])
            if previous_split != row["split"]:
                raise ValueError("synthetic_entity_pool_cross_split")
            family = entity_families.setdefault(key, row["scenario_family"])
            if family != row["scenario_family"]:
                raise ValueError("synthetic_entity_pool_cross_family")
    by_id = {r["id"]: r for r in core}
    for split in ("train", "dev"):
        canonical = loaded[f"canonical/{split}.jsonl.gz"]
        for folder, grpo in (("qwen", False), ("grpo", True)):
            exported = loaded[f"{folder}/{split}.jsonl.gz"]
            if exported != [decoder(r, grpo) for r in canonical]:
                raise ValueError("decoder_canonical_mismatch:" + folder)
    previous = set()
    for size in (1000, 5000, 20000):
        subset = loaded[f"subsets/core-{size}.jsonl.gz"]
        identifiers = {r["id"] for r in subset}
        if not previous <= identifiers or len(subset) > size:
            raise ValueError("subset_not_nested_or_over_cap")
        for row in subset:
            if row != by_id.get(row["id"]) or row["split"] != "train":
                raise ValueError("subset_not_training_member")
        chosen_groups = {r["group_id"] for r in subset}
        if any(r["group_id"] in chosen_groups and r["id"] not in identifiers
               for r in loaded["canonical/train.jsonl.gz"]):
            raise ValueError("subset_splits_group")
        previous = identifiers
    return {"valid": True, "core_rows": len(core), "verified_files": len(manifest["files"]),
            "offsets": "original Unicode code points", "exact_normalized_masked_cross_split": 0,
            "human_review": "pending", "semantic_independence": "not_certified"}
