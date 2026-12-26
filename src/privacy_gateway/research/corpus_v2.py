import csv
import html
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from ..assets import sha256
from . import training_runtime
from .corpus import balanced_subsets, keys, near_duplicate_report, source_audit
from .corpus import validate_row as validate_legacy_row
from .data import read_rows, write_rows
from .policy import make_candidates, policy_payload, policy_target, validate_candidates
from .representation import GROUND_SYSTEM, POLICY_SYSTEM, decode_target, encode_target
from .selection import selection_receipt, stratified_rows
from .synthetic_v3 import (
    GUIDELINE,
    LABELS,
    POLICY_VERSION,
    REGISTRY,
    REVISION,
    connect_components,
    digest,
    generate,
)
from .training_runtime import OFFSET_ABLATION_SYSTEM

ROOT = Path(__file__).resolve().parents[3]
LOCK = ROOT / "research/data-sources-v2.lock.json"
TASKS = {"extraction": ("span_extraction", "grounded"),
         "extraction-offsets": ("span_extraction", "offsets"),
         "policy": ("candidate_policy", "candidate_policy")}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def validate(row, task_type=None, representation=None):
    validate_legacy_row(row)
    if task_type is not None and row.get("task_type") != task_type:
        raise ValueError("task_type_mismatch")
    if representation is not None and row.get("representation") != representation:
        raise ValueError("representation_mismatch")
    if row.get("annotation_guideline_version") != GUIDELINE:
        raise ValueError("annotation_guideline_mismatch")
    if row.get("label_scope") != "all_target_labels" or set(row["annotated_labels"]) != set(LABELS):
        raise ValueError("partial_source_cannot_enter_complete_class_sft")
    if not row.get("identity_component") or row["identity_component"] != row["group_id"]:
        raise ValueError("missing_connected_component")
    for name in ("entity_spans", "required_mask_spans"):
        if name in row:
            validate_legacy_row({**row, "spans": row[name]})
    if row["task_type"] == "span_extraction":
        if row["spans"] != row["entity_spans"]:
            raise ValueError("extraction_gold_must_preserve_entity_semantics")
    elif row["task_type"] == "candidate_policy":
        if row["spans"] != row["required_mask_spans"] or row.get("policy_version") != POLICY_VERSION:
            raise ValueError("policy_gold_or_version_mismatch")
        if row.get("policy_annotation_complete") is not True:
            raise ValueError("complete_policy_annotation_required")
        validate_candidates(row["text"], row["candidates"])
        if row.get("candidate_origin") != "synthetic_oracle" or row["proposer"].get("uses_gold") is not True:
            raise ValueError("synthetic_candidate_provenance_mismatch")
    else:
        raise ValueError("unknown_task_type")
    return row


def canonical(row, task_type, representation):
    result = dict(row)
    result.update(task_type=task_type, representation=representation)
    if task_type == "candidate_policy":
        result["spans"] = row["required_mask_spans"]
        proposer = {"name": "construction_time_annotation_proposals", "revision": REVISION,
                    "uses_gold": True, "threshold": None,
                    "limitations": "Oracle boundary preparation only; not blind end-to-end proposals."}
        result.update(candidate_origin="synthetic_oracle", proposer=proposer)
        result["candidates"] = make_candidates(row["text"], row["proposed_spans"],
                                                origin="synthetic_oracle", proposer=proposer)
        for candidate in result["candidates"]:
            candidate["id"] = "c" + digest(f"candidate-id:{row['id']}:{candidate['start']}:{candidate['label']}")[:12]
        random.Random("candidate-order:" + row["id"]).shuffle(result["candidates"])
        result["proposer"]["candidate_id_and_order"] = "deterministic_permutation_independent_of_gold_actions"
    result.pop("proposed_spans", None)
    return validate(result, task_type, representation)


def decoder(row):
    task, representation, text = row["task_type"], row["representation"], row["text"]
    validate(row, task, representation)
    if task == "span_extraction":
        system = GROUND_SYSTEM if representation == "grounded" else OFFSET_ABLATION_SYSTEM
        content = text
        answer = encode_target(text, row["spans"], representation)
        if decode_target(text, answer, representation) != [{k: s[k] for k in ("start", "end", "label")}
                                                         for s in row["spans"]]:
            raise ValueError("grounded_roundtrip_mismatch")
    else:
        system = POLICY_SYSTEM
        content = policy_payload(text, row["candidates"])
        answer = json.dumps(policy_target(text, row["candidates"], row["spans"]),
                            ensure_ascii=False, separators=(",", ":"))
    result = {k: v for k, v in row.items() if k != "spans"}
    result["gold_spans"] = [{k: s[k] for k in ("start", "end", "label")} for s in row["spans"]]
    result["messages"] = [{"role": "system", "content": system}, {"role": "user", "content": content},
                          {"role": "assistant", "content": answer}]
    return result


def statistics(rows):
    support = defaultdict(set)
    for row in rows:
        for span in row["spans"]:
            support[(span["label"], row["language"], row["split"])].add(row["scenario_family"])
    positives = [r for r in rows if r["spans"]]
    controls = sum(r.get("control_kind") in {"public_entity_keep", "clean_public_artifact"} for r in rows)
    return {"rows": len(rows), "languages": dict(Counter(r["language"] for r in rows)),
            "sources": dict(Counter(r["source"] for r in rows)),
            "labels": dict(Counter(s["label"] for r in rows for s in r["spans"])),
            "families": len({r["scenario_family"] for r in rows}),
            "components": len({r["identity_component"] for r in rows}),
            "negative_rows": sum(not r["spans"] for r in rows), "clean_or_keep_rows": controls,
            "clean_or_keep_fraction": controls / len(rows) if rows else None,
            "cue_free_positives": sum(r.get("explicit_class_cue") is False for r in positives),
            "cue_free_positive_fraction": (sum(r.get("explicit_class_cue") is False for r in positives)
                                            / len(positives)) if positives else None,
            "max_unicode_codepoints": max((len(r["text"]) for r in rows), default=0),
            "long_context_rows": sum(r.get("long_context_stress", False) for r in rows),
            "label_language_family_support": {"|".join(k): {"count": len(v), "families": sorted(v)}
                                               for k, v in sorted(support.items())},
            "source_language_rows": dict(Counter(r["source"] + "|" + r["language"] for r in rows))}


def fixed_dev(rows, limit=300, seed=42):
    buckets = defaultdict(list)
    for row in rows:
        buckets[(row["language"], row["scenario_family"])].append(row)
    chosen = []
    for key in sorted(buckets):
        chosen.append(min(buckets[key], key=lambda r: digest(f"{seed}:coverage:{r['id']}")))
    if len(chosen) > limit:
        raise ValueError("dev_limit_cannot_cover_families_and_languages")
    seen = {r["id"] for r in chosen}
    if limit > len(chosen):
        chosen.extend(stratified_rows([r for r in rows if r["id"] not in seen], limit - len(chosen), seed))
    return sorted(chosen, key=lambda r: r["id"])


def protected_keys(legacy_data, core_v1=None):
    forbidden = {name: set() for name in ("exact", "normalized", "entity_masked", "source_group")}
    proof = {}
    if legacy_data:
        proof["legacy_sources"] = source_audit(Path(legacy_data))
        for split in ("dev", "calibration", "public_eval"):
            for row in read_rows(Path(legacy_data) / f"prepared/{split}.jsonl.gz"):
                for key, value in keys(row).items():
                    forbidden[key].add(value)
    prior_roots = [Path(core_v1)] if core_v1 else []
    if legacy_data and (Path(legacy_data) / "research-v1/manifest.json").is_file():
        discovered = Path(legacy_data) / "research-v1"
        if not any(root.resolve() == discovered.resolve() for root in prior_roots):
            prior_roots.append(discovered)
    for root in prior_roots:
        manifest = json.loads((root / "manifest.json").read_text())
        prior = {"manifest_sha256": sha256(root / "manifest.json"), "files": {}}
        for name, entry in manifest["files"].items():
            if entry["split"] != "dev" or not entry["format"].startswith("canonical"):
                continue
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError("unsafe_prior_dev_manifest_path")
            if sha256(root / name) != entry["sha256"]:
                raise ValueError("core_v1_dev_hash_mismatch")
            prior["files"][name] = entry["sha256"]
            for row in read_rows(root / name):
                for key, value in keys(row).items():
                    forbidden[key].add(value)
        proof.setdefault("prior_development_views", []).append(prior)
    return forbidden, proof


def annotation_signature(row):
    value = {
        "entity_spans": sorted((s["start"], s["end"], s["label"]) for s in row["entity_spans"]),
        "required_mask_spans": (sorted((s["start"], s["end"], s["label"])
                                       for s in row["required_mask_spans"])
                                if "required_mask_spans" in row else None),
        "contextual_policy": sorted((m["start"], m["end"], m["label"], m.get("policy_action"),
                                     m.get("is_target_entity"), m.get("semantic_type"))
                                    for m in row.get("contextual_mentions", [])),
        "proposed_spans": (sorted((s["start"], s["end"], s["label"]) for s in row["proposed_spans"])
                           if "proposed_spans" in row else None),
        "candidate_hard_masks": sorted((c["start"], c["end"], c["label"], c.get("hard_mask"))
                                       for c in row.get("candidates", [])),
        "policy_version": row.get("policy_version"),
        "policy_annotation_complete": row.get("policy_annotation_complete"),
        "annotation_guideline_version": row.get("annotation_guideline_version"),
        "label_scope": row.get("label_scope"),
        "annotated_labels": sorted(row.get("annotated_labels", [])),
    }
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def quarantine(rows, forbidden, exclusions):
    signatures = defaultdict(set)
    for row in rows:
        key = digest(row["text"])
        signatures[key].add(annotation_signature(row))
    conflicts = {k for k, v in signatures.items() if len(v) > 1}
    seen, kept = {}, []
    for row in sorted(rows, key=lambda r: (r["split"] != "dev", r["id"])):
        reason = None
        if digest(row["text"]) in conflicts:
            reason = "conflicting_exact_annotations_all_members"
        if row.get("development_exposed") is True and row["split"] == "train":
            reason = "inherited_development_exposure"
        for kind, value in keys(row).items():
            if value in forbidden[kind]:
                reason = "protected_or_prior_dev_" + kind
        exact = digest(row["text"])
        if exact in seen and reason is None:
            reason = "exact_duplicate"
        if reason:
            exclusions.append({"id": row["id"], "source": row["source"], "split": row["split"],
                               "reason": reason})
        else:
            seen[exact] = row["split"]
            kept.append(row)
    return kept


def legacy_train(root, limit, exclusions):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    entry = manifest["files"]["canonical/train.jsonl.gz"]
    if sha256(root / "canonical/train.jsonl.gz") != entry["sha256"]:
        raise ValueError("core_v1_train_hash_mismatch")
    candidates = []
    for row in read_rows(root / "canonical/train.jsonl.gz"):
        if row["source"] != "gretelai/gretel-pii-masking-en-v1":
            continue
        if row.get("label_scope") != "all_target_labels":
            exclusions.append({"id": row["id"], "reason": "legacy_partial_source"})
            continue
        result = dict(row)
        result.update(entity_spans=row["spans"], identity_component=row["group_id"],
                      annotation_guideline_version=GUIDELINE, explicit_class_cue=None,
                      development_exposed=False, inherited_scope="legacy_source_silver_entity_semantics",
                      policy_annotation_complete=False)
        candidates.append(result)
    return stratified_rows(candidates, limit, 42)


def intake(root, output, lock, limit=100):
    import pyarrow.parquet as parquet

    root = Path(root)
    files, queue, stats = {}, [], {}
    for source in lock["auxiliary_sources"]:
        directory = root / source["repo_id"].replace("/", "--")
        for file in source["files"]:
            path = directory / file["path"]
            if sha256(path) != file["sha256"]:
                raise ValueError("auxiliary_source_hash_mismatch:" + file["path"])
        data_file = next(f for f in source["files"] if f["path"].endswith((".csv", ".parquet")))
        path = directory / data_file["path"]
        if path.suffix == ".csv":
            with path.open(encoding="utf-8", newline="") as stream:
                records = list(csv.DictReader(stream))
        else:
            records = parquet.read_table(path).to_pylist()
        if len(records) != source["rows"]:
            raise ValueError("auxiliary_source_row_count_mismatch")
        indexed = sorted(enumerate(records), key=lambda item: digest(
            source["repo_id"] + ":" + str(item[1].get("id", item[0]))))[:limit]
        for index, record in indexed:
            source_entities = record.get("entities", [])
            invalid_offsets = []
            for entity in source_entities:
                start, end = entity.get("start"), entity.get("end")
                if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(record["text"]):
                    invalid_offsets.append("invalid_source_offset")
            types = sorted({e.get("type") for e in source_entities if e.get("type")})
            if "ner_tags" in record:
                tags = json.loads(record["ner_tags"])
                types = sorted({tag[2:] for tag in tags if tag != "O"})
            queue.append({"id": source["repo_id"] + ":" + str(record.get("id", index)),
                          "text": record["text"], "source": source["repo_id"],
                          "source_revision": source["revision"], "license": source["license"],
                          "source_file_sha256": data_file["sha256"], "source_row_index": index,
                          "source_split": "train", "source_types": types,
                          "supervised_source_types": record.get("supervised_types"),
                          "source_group": record.get("group_id"),
                          "annotation_method": record.get("annotation_method", "upstream_token_BIO_no_character_projection"),
                          "development_exposed": record.get("development_exposed", "unknown"),
                          "source_families": record.get("source_families", []),
                          "label_scope": "partial_source_types_not_complete_target_classes",
                          "task_type": "auxiliary_reannotation", "sft_eligible": False,
                          "human_reviewed": False, "projection": "none_original_nested_or_token_annotations_retained",
                          "quarantine_reasons": invalid_offsets + ["complete_target_reannotation_required"],
                          "original_record": record})
        stats[source["repo_id"]] = {"source_rows": len(records), "selected_rows": len(indexed),
                                    "revision": source["revision"], "data_sha256": data_file["sha256"]}
    path = output / "reannotation-queue.jsonl.gz"
    write_rows(path, queue)
    files[path.name] = {"sha256": sha256(path), "rows": len(queue), "format": "partial_source_reannotation",
                        "split": "auxiliary_only"}
    manifest = {"schema_version": 2, "task_type": "auxiliary_reannotation", "sft_eligible": False,
                "human_review_status": "pending", "files": files, "sources": stats,
                "policy": "No class mapping or negative inference. Original source semantics and nested/token annotations retained."}
    write_json(output / "manifest.json", manifest)
    return manifest


def review(root, rows):
    write_rows(root / "review/samples.jsonl.gz", rows)
    parts = ["<!doctype html><meta charset='utf-8'><title>Human development review pending</title>",
             "<style>body{max-width:1000px;margin:2em auto;font:16px sans-serif}pre{white-space:pre-wrap;overflow-wrap:anywhere}article{border-top:1px solid #999;padding:1em}</style>",
             "<h1>Human review pending</h1><p>All selected development IDs are included. Programmatic annotations are not human gold. Review extraction entities and required masking separately. Oracle proposals do not establish end-to-end quality.</p>"]
    for row in rows:
        fields = {k: row.get(k) for k in ("task_type", "language", "scenario_family", "identity_component",
                  "entity_spans", "required_mask_spans", "contextual_mentions", "candidate_origin")}
        parts.append("<article><h2>" + html.escape(row["id"]) + "</h2><pre>" + html.escape(row["text"])
                     + "</pre><pre>" + html.escape(json.dumps(fields, ensure_ascii=False)) + "</pre></article>")
    (root / "review/index.html").write_text("\n".join(parts), encoding="utf-8")


def save_task(root, rows, components, proof, exclusions, task_type, representation, seed):
    root.mkdir(parents=True, exist_ok=False)
    records = [canonical(row, task_type, representation) for row in rows]
    records.sort(key=lambda row: row["id"])
    train, dev = ([r for r in records if r["split"] == split] for split in ("train", "dev"))
    selected = fixed_dev(dev, min(300, len(dev)), seed)
    views = {"balanced-dev": selected, "loss-dev": selected,
             "cue-free-dev": [r for r in dev if r.get("explicit_class_cue") is False and r["spans"]],
             "long-entity-dev": [r for r in dev if r.get("long_context_stress") or any(
                 len(s["text"]) > 80 for s in r["spans"])]}
    manifest = {"schema_version": 2, "task_type": task_type, "representation": representation,
                "annotation_guideline_version": GUIDELINE, "policy_version": POLICY_VERSION,
                "labels": list(LABELS), "seed": seed, "files": {}, "provenance": proof,
                "contains_final_holdout": False, "exported_splits": ["train", "dev"],
                "human_review_status": "pending", "human_review": {
                    "status": "pending", "scope": "development_model_selection", "guideline_version": GUIDELINE,
                    "receipt_path": "review/receipt.pending.json", "all_selected_dev_ids_queued": True},
                "dev_selection": {}, "quality": {"train": statistics(train), "dev": statistics(dev)},
                "limitations": ["Synthetic and upstream silver labels are not human gold.",
                    "Sixty designed families are an engineering diversity floor, not a population generalization guarantee.",
                    "Common names, public filenames and libraries may intentionally repeat across unrelated personas.",
                    "Persona IDs, family, translation and policy-pair relationships define actual components; ordinary vocabulary does not.",
                    "All policy proposals are synthetic oracle; blind proposer recall and deployment quality remain unmeasured.",
                    "Long documents and entities are retained; adapter failures must remain in quality denominators.",
                    "Manual review and fresh final evaluation remain required; agents cannot approve the human gate."]}

    def save(name, value, split, format_name):
        path = root / name
        write_rows(path, value)
        manifest["files"][name] = {"sha256": sha256(path), "rows": len(value), "split": split,
                                    "format": format_name}

    for split, part in (("train", train), ("dev", dev)):
        save(f"canonical/{split}.jsonl.gz", part, split, "canonical")
        save(f"qwen/{split}.jsonl.gz", [decoder(row) for row in part], split, "qwen_sft")
    for size, part in balanced_subsets(train, seed=seed).items():
        save(f"subsets/core-{size}.jsonl.gz", part, "train", "canonical_subset")
    for name, part in views.items():
        save(f"subsets/{name}.jsonl.gz", part, "dev", "canonical_subset")
        manifest["dev_selection"][name] = selection_receipt(part, seed=seed,
                                                           strategy="frozen_language_family_balanced" if name in {"balanced-dev", "loss-dev"} else "diagnostic_slice")
    manifest["dev_selection"]["quality"] = manifest["dev_selection"]["balanced-dev"]
    manifest["dev_selection"]["loss"] = manifest["dev_selection"]["loss-dev"]
    save("reports/exclusions.jsonl.gz", exclusions, "none", "exclusion_log")
    save("reports/components.jsonl.gz", components, "train_dev_review", "component_report")
    screen = near_duplicate_report(records)
    manifest["quality"]["near_duplicates"] = screen
    manifest["quality"]["near_duplicate_review_status"] = "pending_review" if screen["flagged_pairs"] else "no_pairs_in_bounded_screen"
    save("reports/near-duplicate-review.jsonl.gz", screen["flagged_pairs"], "train_dev_review", "near_duplicate_review")
    write_json(root / "reports/selection.json", manifest["dev_selection"])
    manifest["files"]["reports/selection.json"] = {"sha256": sha256(root / "reports/selection.json"),
        "rows": 1, "split": "train_dev_review", "format": "selection_receipts"}
    review(root, selected)
    for name, format_name in (("review/samples.jsonl.gz", "canonical_review"), ("review/index.html", "html_review")):
        manifest["files"][name] = {"sha256": sha256(root / name), "rows": len(selected),
                                    "split": "train_dev_review", "format": format_name}
    write_json(root / "manifest.json", manifest)
    write_json(root / "review/receipt.pending.json", {
        "status": "pending", "manifest_sha256": sha256(root / "manifest.json"),
        "scope": "development_model_selection", "guideline_version": GUIDELINE,
        "reviewer": None, "reviewer_role": None, "reviewed_at": None, "reviewed_ids": [],
        "queued_ids": [r["id"] for r in selected], "method": "human_annotation_review",
        "unresolved": ["All selected development IDs require human annotation review and adjudication."]})
    return audit(root)


def prepare(output, legacy_data=None, core_v1=None, aux_intake_dir=None, seed=42, personas=10,
            legacy_train_limit=2000, intake_limit=100):
    output = Path(output)
    if output.exists():
        raise ValueError("output_must_be_new")
    if legacy_data is None:
        raise ValueError("frozen_legacy_data_required_for_protected_exclusions")
    forbidden, source_proof = protected_keys(legacy_data, core_v1)
    exclusions = []
    rows = list(generate(seed, personas))
    components, edges = connect_components(rows)
    rows = quarantine(rows, forbidden, exclusions)
    components, edges = connect_components(rows)
    proof = {"input_protection": source_proof, "generator_revision": REVISION,
             "protected_sources_verified": legacy_data is not None,
             "generator_parameters": {"seed": seed, "personas_per_family": personas,
                                      "private_variants": 3, "control_variants": 1},
             "component_relationship_unions": edges,
             "source_lock_sha256": sha256(LOCK), "scenario_registry_sha256": sha256(REGISTRY),
             "code_sha256": {name: sha256(Path(training_runtime.__file__) if name.endswith("training_runtime.py") else ROOT / name) for name in (
                 "src/privacy_gateway/research/synthetic_v3.py", "src/privacy_gateway/research/corpus_v2.py",
                 "src/privacy_gateway/research/representation.py", "src/privacy_gateway/research/policy.py",
                 "src/privacy_gateway/research/selection.py", "src/privacy_gateway/research/training_runtime.py",
                 "scripts/prepare_research_v2.py")}}
    synthetic_stats = {split: statistics([r for r in rows if r["split"] == split]) for split in ("train", "dev")}
    if synthetic_stats["train"]["families"] < 40 or synthetic_stats["dev"]["families"] < 20:
        raise ValueError("family_diversity_floor_failed")
    for split, stats in synthetic_stats.items():
        if not .2 <= stats["clean_or_keep_fraction"] <= .3 or stats["cue_free_positive_fraction"] < .5:
            raise ValueError("predeclared_design_quota_failed:" + split)
    dev_support = synthetic_stats["dev"]["label_language_family_support"]
    if any(dev_support.get(f"{label}|{language}|dev", {}).get("count", 0) < 5
           for label in LABELS for language in ("ru", "en", "mixed")):
        raise ValueError("dev_label_language_family_support_below_five")
    proof["synthetic_design_quotas"] = synthetic_stats
    extraction_rows = list(rows)
    if core_v1 and legacy_train_limit:
        inherited = legacy_train(core_v1, legacy_train_limit, exclusions)
        inherited = quarantine(inherited, forbidden, exclusions)
        extraction_rows.extend(inherited)
        inherited_groups = defaultdict(list)
        for row in inherited:
            inherited_groups[row["identity_component"]].append(row)
        for component, members in inherited_groups.items():
            components.append({"component_id": component, "split": "train", "rows": len(members),
                               "scenario_families": sorted({r["scenario_family"] for r in members}),
                               "source": members[0]["source"],
                               "languages": dict(Counter(r["language"] for r in members)),
                               "ids_sha256": digest(json.dumps(sorted(r["id"] for r in members)))})
    output.mkdir(parents=True)
    results = {}
    for name, (task_type, representation) in TASKS.items():
        task_rows = rows if task_type == "candidate_policy" else extraction_rows
        task_components = [c for c in components if task_type != "candidate_policy" or c["source"] == "local-developer-synthetic-v3"]
        results[name] = save_task(output / name, task_rows, task_components, proof, exclusions,
                                  task_type, representation, seed)
    if aux_intake_dir:
        results["auxiliary"] = intake(aux_intake_dir, output / "auxiliary", json.loads(LOCK.read_text()), intake_limit)
    spotcheck = stratified_rows([canonical(r, "span_extraction", "grounded") for r in rows
                                if r["split"] == "train"], 60, seed)
    write_rows(output / "review/train-spotcheck.jsonl.gz", spotcheck)
    write_json(output / "preparation.json", {"schema_version": 2, "roots": results,
        "human_review_status": "pending", "provenance": proof,
        "train_spotcheck": {"path": "review/train-spotcheck.jsonl.gz", "rows": len(spotcheck),
                            "sha256": sha256(output / "review/train-spotcheck.jsonl.gz"),
                            "scope": "training_annotation_spotcheck_not_development_approval"}})
    return {"output": str(output), "roots": results, "human_review_status": "pending"}


def audit(root):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("schema_version") != 2 or (manifest.get("task_type"), manifest.get("representation")) not in TASKS.values():
        raise ValueError("unsupported_task_manifest")
    if manifest.get("contains_final_holdout") is not False or manifest.get("annotation_guideline_version") != GUIDELINE:
        raise ValueError("manifest_scope_or_guideline_mismatch")
    loaded = {}
    for name, entry in manifest["files"].items():
        path = root / name
        if Path(name).is_absolute() or ".." in Path(name).parts or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("unsafe_manifest_path")
        if sha256(path) != entry["sha256"]:
            raise ValueError("file_hash_mismatch:" + name)
        if entry["format"] == "html_review":
            continue
        rows = [json.loads(path.read_text())] if entry["format"] == "selection_receipts" else list(read_rows(path))
        if len(rows) != entry["rows"]:
            raise ValueError("file_row_count_mismatch:" + name)
        loaded[name] = rows
        if entry["format"].startswith("canonical"):
            for row in rows:
                validate(row, manifest["task_type"], manifest["representation"])
                if entry["split"] in {"train", "dev"} and row["split"] != entry["split"]:
                    raise ValueError("file_split_mismatch")
    core = loaded["canonical/train.jsonl.gz"] + loaded["canonical/dev.jsonl.gz"]
    by_id, split_keys, exact_seen = {}, defaultdict(dict), set()
    for row in core:
        if row["id"] in by_id:
            raise ValueError("duplicate_id")
        by_id[row["id"]] = row
        exact = digest(row["text"])
        if exact in exact_seen:
            raise ValueError("duplicate_exact_text")
        exact_seen.add(exact)
        row_keys = {**keys(row), "identity_component": row["identity_component"],
                    "identity_group": row.get("identity_group"),
                    "scenario_family": row["source"] + ":" + row["scenario_family"]}
        for key, value in row_keys.items():
            if value is None:
                continue
            previous = split_keys[key].setdefault(value, row["split"])
            if previous != row["split"]:
                raise ValueError("cross_split_" + key)
    actual_components = defaultdict(list)
    for row in core:
        actual_components[row["identity_component"]].append(row)
    reported = {r["component_id"]: r for r in loaded["reports/components.jsonl.gz"]}
    if reported.keys() != actual_components.keys():
        raise ValueError("component_report_membership_mismatch")
    for component, members in actual_components.items():
        if len({r["source"] for r in members}) != 1 or len({r["split"] for r in members}) != 1:
            raise ValueError("component_crosses_source_or_split")
        report = reported[component]
        if report["rows"] != len(members) or report["ids_sha256"] != digest(json.dumps(sorted(r["id"] for r in members))):
            raise ValueError("component_report_count_or_ids_mismatch")
    for split in ("train", "dev"):
        if loaded[f"qwen/{split}.jsonl.gz"] != [decoder(r) for r in loaded[f"canonical/{split}.jsonl.gz"]]:
            raise ValueError("decoder_canonical_mismatch")
    for name, rows in loaded.items():
        if name.startswith("subsets/"):
            if any(row != by_id.get(row["id"]) for row in rows):
                raise ValueError("subset_not_canonical")
    selected = loaded["subsets/balanced-dev.jsonl.gz"]
    if {r["id"] for r in selected} != {r["id"] for r in loaded["review/samples.jsonl.gz"]}:
        raise ValueError("human_queue_does_not_cover_selected_dev")
    if len({r["scenario_family"] for r in selected}) < 20:
        raise ValueError("selected_dev_lacks_20_families")
    counts = Counter(r["language"] for r in selected)
    if max(counts.values()) - min(counts.values()) > 1:
        raise ValueError("selected_dev_not_language_balanced")
    pending = json.loads((root / "review/receipt.pending.json").read_text())
    if pending.get("manifest_sha256") != sha256(root / "manifest.json") or pending.get("status") != "pending":
        raise ValueError("pending_review_binding_invalid")
    return {"valid": True, "task_type": manifest["task_type"], "representation": manifest["representation"],
            "train_rows": len(loaded["canonical/train.jsonl.gz"]), "dev_rows": len(loaded["canonical/dev.jsonl.gz"]),
            "selected_dev_rows": len(selected), "selected_dev_families": len({r["scenario_family"] for r in selected}),
            "selected_dev_languages": dict(counts), "human_review_status": "pending",
            "files_verified": len(manifest["files"]), "manifest_sha256": sha256(root / "manifest.json")}
