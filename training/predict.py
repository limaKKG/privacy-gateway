"""Pinned baseline/checkpoint inference on explicit canonical dev inputs only."""

import argparse
import contextlib
import gzip
import hashlib
import importlib.metadata
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from privacy_gateway.assets import sha256, verify_model  # noqa: E402
from privacy_gateway.research.rewards import parse_completion, validate_spans  # noqa: E402
from privacy_gateway.research.sources import TRAIN_LABELS  # noqa: E402
from privacy_gateway.research.training_runtime import (  # noqa: E402
    DATA_SELECTION_SEED,
    EXPECTED,
    GROUND_SYSTEM,
    OFFSET_ABLATION_SYSTEM,
    ORACLE_ORIGINS,
    POLICY_SYSTEM,
    QWEN_BASE_PRECISION_POLICY,
    ROOT,
    apply_policy,
    check_cuda,
    check_environment,
    decode_target,
    estimated_budget,
    gpu_job_lock,
    load_config,
    policy_payload,
    prepare_frozen_qwen_base,
    run_watchdog,
    runtime_recipe,
    safe_path,
    selection_receipt,
    source_receipt,
    stratified_rows,
    task_contract,
    validate_candidates,
    write_json,
)


def load_dev(corpus_root, limit, seed, *, gold=None, gold_sha256=None, config=None):
    contract = task_contract(config) if config is not None else None
    if gold:
        path = Path(gold).resolve()
        safe_path(path.parent, path.name)
        if not isinstance(gold_sha256, str) or len(gold_sha256) != 64:
            raise ValueError("standalone dev gold requires an explicit --gold-sha256")
        metadata = {"sha256": gold_sha256}
        proof = {"origin": "explicit_dev_gold", "file": str(path)}
    else:
        root = Path(corpus_root).resolve()
        manifest_path = root / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("schema_version") not in {1, 2} or set(manifest.get("labels", [])) != set(TRAIN_LABELS):
            raise ValueError("corpus schema/taxonomy mismatch")
        if config is not None and config["schema_version"] != manifest["schema_version"]:
            raise ValueError("prediction config and corpus schema versions differ")
        if contract is not None and task_contract(manifest) != contract:
            raise ValueError("prediction config task/representation differs from corpus")
        for relative in manifest["files"]:
            safe_path(root, relative)
        relative = "canonical/dev.jsonl.gz"
        metadata = manifest["files"][relative]
        if metadata.get("split") != "dev" or metadata.get("format") != "canonical":
            raise ValueError("inference permits canonical dev only")
        path = safe_path(root, relative)
        proof = {"manifest_sha256": sha256(manifest_path), "file": relative}
    if sha256(path) != metadata["sha256"]:
        raise ValueError("dev corpus hash mismatch")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as source:
        rows = [json.loads(line) for line in source]
    if not rows or len(rows) != metadata.get("rows", len(rows)):
        raise ValueError("dev corpus row count mismatch")
    source_rows = len(rows)
    identifiers = set()
    for row in rows:
        identifier = row.get("id")
        if not isinstance(identifier, str) or not identifier or identifier in identifiers:
            raise ValueError("dev id missing/duplicate")
        identifiers.add(identifier)
        if row.get("split") != "dev" or row.get("label_scope") != "all_target_labels":
            raise ValueError("only fully annotated dev rows are accepted")
        if set(row.get("annotated_labels", [])) != set(TRAIN_LABELS):
            raise ValueError("partial-label evaluation must use a separate explicit protocol")
        validate_spans(row["text"], [{k: s[k] for k in ("start", "end", "label")}
                                      for s in row["spans"]])
        if contract is not None:
            if config["schema_version"] == 2 and (
                row.get("schema_version", 2) != 2 or row.get("task_type") != contract[0]
                or row.get("representation") != contract[1]
            ):
                raise ValueError("schema 2 prediction requires explicit matching row task/representation")
            row_contract = task_contract(row) if "task_type" in row else ("span_extraction", "offsets")
            if row_contract != contract:
                raise ValueError("prediction row task/representation differs from config")
            if contract[0] == "candidate_policy":
                validate_candidates(row["text"], row["candidates"])
    if config is not None and config.get("schema_version") == 2:
        rows = stratified_rows(rows, limit, seed)
        proof["selection"] = selection_receipt(rows, seed=seed)
    else:
        rows.sort(key=lambda row: row["id"])
        random.Random(seed).shuffle(rows)
        if limit:
            rows = rows[:limit]
    selection = hashlib.sha256(json.dumps(sorted(row["id"] for row in rows)).encode()).hexdigest()
    return rows, {**proof, "sha256": metadata["sha256"], "source_rows": source_rows,
                  "data_selection_seed": seed,
                  "selected_rows": len(rows), "selected_ids_sha256": selection}


def load_system_prompt(corpus_root):
    """Use the exact preparation prompt; no gold/assistant content enters inference."""
    root = Path(corpus_root)
    manifest = json.loads((root / "manifest.json").read_text())
    metadata = manifest["files"]["qwen/dev.jsonl.gz"]
    path = safe_path(root, "qwen/dev.jsonl.gz")
    if metadata.get("split") != "dev" or metadata.get("format") != "qwen_sft":
        raise ValueError("prompt source must be qwen dev")
    if sha256(path) != metadata["sha256"]:
        raise ValueError("prompt source hash mismatch")
    with gzip.open(path, "rt", encoding="utf-8") as source:
        first = json.loads(next(source))
    prompt = first["messages"][0]
    if prompt.get("role") != "system" or not isinstance(prompt.get("content"), str):
        raise ValueError("invalid system prompt source")
    return prompt["content"], {"source_sha256": metadata["sha256"],
                              "system_prompt_sha256": hashlib.sha256(prompt["content"].encode()).hexdigest()}


def prediction_prompt(corpus_root, options):
    representation = options.get("representation", "offsets")
    expected = {"grounded": GROUND_SYSTEM, "candidate_policy": POLICY_SYSTEM}.get(representation)
    if representation == "offsets" and options.get("config_schema_version", 1) == 2:
        expected = OFFSET_ABLATION_SYSTEM
    if options.get("gold"):
        if expected is not None:
            prompt = expected
            return prompt, {"source": "versioned_representation_contract", "representation": representation,
                            "system_prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()}
        path = Path(options["system_prompt_file"]).resolve()
        prompt = path.read_text().rstrip("\n")
        if not prompt:
            raise ValueError("empty system prompt")
        return prompt, {"file": str(path), "file_sha256": sha256(path),
                        "system_prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()}
    prompt, proof = load_system_prompt(corpus_root)
    if expected is not None and prompt != expected:
        raise ValueError("prediction system prompt differs from representation contract")
    return prompt, proof


def verify_checkpoint(path, config, model_info):
    root = Path(path).resolve()
    manifest_path = root / "checkpoint-manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if not isinstance(manifest.get("files"), dict) or not manifest["files"]:
        raise ValueError("checkpoint file manifest missing")
    for name, digest in manifest["files"].items():
        file_path = safe_path(root, name)
        if sha256(file_path) != digest:
            raise ValueError("checkpoint integrity mismatch")
    parent = json.loads((root.parent / "receipt.json").read_text())
    if (parent.get("status") != "complete" or not parent.get("training_executed")
            or parent.get("config", {}).get("model") != config["model"]
            or parent.get("model", {}).get("revision") != model_info["revision"]):
        raise ValueError("checkpoint needs a completed matching training receipt")
    if task_contract(parent["config"]) != task_contract(config):
        raise ValueError("checkpoint task/representation differs from inference")
    if config["method"] == "qwen_sft" and config.get("schema_version") == 2:
        prompt = {"grounded": GROUND_SYSTEM, "offsets": OFFSET_ABLATION_SYSTEM,
                  "candidate_policy": POLICY_SYSTEM}[config["representation"]]
        if parent.get("corpus", {}).get("system_prompt_sha256") != hashlib.sha256(prompt.encode()).hexdigest():
            raise ValueError("checkpoint training prompt differs from representation contract")
    if config["method"] == "qwen_sft" and parent.get(
        "qwen_base_precision_policy"
    ) != QWEN_BASE_PRECISION_POLICY:
        raise ValueError("checkpoint frozen-base precision policy mismatch")
    expected = "adapter_model.safetensors" if config["method"] == "qwen_sft" else "model.safetensors"
    if expected not in manifest["files"]:
        raise ValueError("checkpoint does not contain expected weights")
    return {"path": str(root), "manifest_sha256": sha256(manifest_path),
            "training_receipt_sha256": sha256(root.parent / "receipt.json"),
            "step": manifest["step"], "files": manifest["files"]}


def decode_completion(text, completion, representation="offsets"):
    """Strict bounded JSON, no bracket extraction, repair, normalization or guessing."""
    try:
        if representation != "offsets":
            return {"spans": decode_target(text, completion, representation), "parse_error": None}
        spans = parse_completion(text, completion)
    except (ValueError, TypeError, RecursionError) as exc:
        return {"spans": [], "parse_error": f"invalid_completion: {exc}",
                "raw_completion": completion[:16384] if isinstance(completion, str) else None}
    return {"spans": [{"start": a, "end": b, "label": label} for a, b, label in spans],
            "parse_error": None}


def qwen_inputs(tokenizer, text, system, maximum):
    prefix = tokenizer.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": text}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    inputs = tokenizer(prefix, add_special_tokens=False, truncation=False, return_tensors="pt")
    if inputs["input_ids"].shape[-1] > maximum:
        raise ValueError("input_exceeds_limit_no_truncation")
    return inputs


def gliner_no_truncation(model, text):
    processor = model.data_processor
    words = [token for token, _, _ in processor.words_splitter(text)]
    if len(words) > model.config.max_len:
        raise ValueError("gliner_word_limit_no_truncation")
    inputs, _ = processor.prepare_inputs([words], [list(TRAIN_LABELS.values())])
    if processor.preprocess_text:
        inputs = processor.prepare_texts(inputs)
    encoded = processor.transformer_tokenizer(inputs, is_split_into_words=True, truncation=False)
    count = len(encoded["input_ids"][0])
    limit = processor.transformer_tokenizer.model_max_length
    if limit < 1_000_000 and count > limit:
        raise ValueError("gliner_subword_limit_no_truncation")
    return count


def predict_rows(rows, infer, synchronize, destination, warmup, *, row_aware=False):
    """Every input id gets one result, including format, length and inference failures."""
    warmup_errors = []
    for row in rows[:warmup]:
        try:
            synchronize()
            infer(inference_row(row) if row_aware else row["text"])
            synchronize()
        except Exception as exc:
            warmup_errors.append(type(exc).__name__ + ": " + str(exc))
    counts = Counter()
    with Path(destination).open("x", encoding="utf-8") as output:
        for row in rows:
            start = time.perf_counter()
            try:
                synchronize()
                start = time.perf_counter()
                result = infer(inference_row(row) if row_aware else row["text"])
                synchronize()
            except Exception as exc:
                result = {"spans": [], "parse_error": f"inference_failure: {type(exc).__name__}: {exc}"}
                if row_aware:
                    result.update(blocked=True, completion=None, decisions={}, hard_mask_overrides=[])
                try:
                    synchronize()
                except Exception:
                    pass
            result.update(id=row["id"], latency_ms=max(0.0, (time.perf_counter() - start) * 1000))
            counts["documents"] += 1
            counts["parse_failures"] += bool(result.get("parse_error"))
            output.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
            output.flush()
    return {**counts, "warmup_rows": min(warmup, len(rows)), "warmup_errors": warmup_errors,
            "latency_scope": "serial batch=1 preprocessing+inference+decode; load/warmup excluded"}


def inference_row(row):
    return {key: row[key] for key in ("id", "text", "candidates", "candidate_origin", "proposer",
                                     "proposer_error") if key in row}


def policy_input(row, oracle_diagnostic=False):
    if row.get("proposer_error"):
        raise ValueError(f"proposer_failure: {row['proposer_error']}")
    origin, proposer = row.get("candidate_origin"), row.get("proposer")
    if not origin or not isinstance(proposer, dict) or not proposer:
        raise ValueError("candidate policy requires proposer provenance")
    if not oracle_diagnostic and (origin in ORACLE_ORIGINS or proposer.get("uses_gold") is not False):
        raise ValueError("blind policy prediction rejects oracle or unspecified proposals")
    return policy_payload(row["text"], row["candidates"])


def finalize_predictions(rows, partial, destination, failure=None, *, policy=False):
    records = {}
    malformed_lines = 0
    if Path(partial).exists():
        for line in Path(partial).read_text().splitlines():
            try:
                record = json.loads(line)
                if record["id"] in records:
                    raise ValueError("duplicate worker prediction id")
                records[record["id"]] = record
            except (ValueError, KeyError):
                malformed_lines += 1
    expected = {row["id"] for row in rows}
    if not records.keys() <= expected:
        raise ValueError("worker emitted an unexpected prediction id")
    missing = 0
    with Path(destination).open("x", encoding="utf-8") as output:
        for row in rows:
            record = records.get(row["id"])
            if record is None:
                missing += 1
                record = {"id": row["id"], "spans": [], "parse_error": failure or "worker_missing_prediction",
                          "latency_ms": None, "latency_observed": False}
                if policy:
                    record.update(blocked=True, completion=None, decisions={}, hard_mask_overrides=[])
            output.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    return {"missing_worker_records": missing, "malformed_worker_lines": malformed_lines}


def decode_generated(tokenizer, ids, text, representation, length, limit):
    eos = tokenizer.eos_token_id
    stopped = eos in ids
    if stopped:
        ids = ids[:ids.index(eos)+1]
    completion = tokenizer.decode(ids[:-1] if stopped else ids, skip_special_tokens=False)
    result = decode_completion(text, completion, representation)
    result.update(completion=completion, input_tokens=length, output_tokens=len(ids),
                  stopped_with_eos=stopped, generation_hit_limit=not stopped and len(ids)==limit)
    return result


def batch_extract(rows, tokenizer, model, system, options, destination, device="cuda:0"):
    """Length-bucketed greedy extraction. Never present batch time as single-query latency."""
    import torch

    size = options["batch_size"]
    eos = tokenizer.eos_token_id
    limit = options["max_new_tokens"]
    start = time.perf_counter()
    pending = []
    counts = Counter(documents=0, parse_failures=0, retries=0)
    with Path(destination).open("x", encoding="utf-8") as output:
        def emit(row, result):
            result.update(id=row["id"], latency_ms=None, latency_observed=False)
            counts["documents"] += 1
            counts["parse_failures"] += bool(result.get("parse_error"))
            print(json.dumps(result, ensure_ascii=False, allow_nan=False), file=output, flush=True)

        def failure(row, exc):
            emit(row, {"spans": [], "parse_error": f"inference_failure: {type(exc).__name__}: {exc}"})

        def generate(group):
            width = max(len(ids) for _,ids in group)
            padded = torch.full((len(group),width),eos,dtype=torch.long)
            mask = torch.zeros_like(padded)
            for i,(_,ids) in enumerate(group):
                padded[i,-len(ids):] = ids
                mask[i,-len(ids):] = 1
            with torch.inference_mode():
                out = model.generate(input_ids=padded.to(device), attention_mask=mask.to(device),
                    do_sample=False, num_beams=1, use_cache=True, max_new_tokens=limit,
                    pad_token_id=eos, eos_token_id=eos)
            return out[:,width:].tolist()

        def run(group):
            try:
                tick = time.perf_counter()
                answers = generate(group)
            except Exception as exc:
                if len(group)==1:
                    failure(group[0][0],exc)
                    return
            else:
                elapsed = (time.perf_counter()-tick)*1000
                for (row,ids),answer in zip(group,answers,strict=True):
                    try:
                        result = decode_generated(tokenizer,answer,row["text"],options["representation"],len(ids),limit)
                    except Exception as exc:
                        failure(row,exc)
                        continue
                    result.update(batch_size=len(group),batch_generation_ms=elapsed)
                    emit(row,result)
                return
            counts["retries"] += 1
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
            mid=len(group)//2
            run(group[:mid])
            run(group[mid:])

        for row in rows:
            try:
                ids=qwen_inputs(tokenizer,row["text"],system,options["max_input_tokens"])["input_ids"][0]
                pending.append((row,ids))
            except Exception as exc:
                failure(row,exc)
        pending.sort(key=lambda pair:(len(pair[1]),pair[0]["id"]))
        for offset in range(0,len(pending),size):
            run(pending[offset:offset+size])
    elapsed=time.perf_counter()-start
    return dict(counts,wall_seconds=elapsed,documents_per_second=len(rows)/elapsed,
                batch_size=size,warmup_rows=0,warmup_errors=[],
                latency_scope="batch throughput including tokenization and decoding, no single-query timing")


def inference_worker(receipt_path):
    import torch

    receipt = json.loads(Path(receipt_path).read_text())
    options = receipt["options"]
    output = Path(receipt["output"])
    if sha256(__file__) != receipt["prediction_source_sha256"]:
        raise ValueError("prediction source changed after launch")
    if source_receipt()["sha256"] != receipt["source"]["sha256"]:
        raise ValueError("research sources changed after launch")
    config, model_info = load_config(receipt["config_path"])
    if config != receipt["config"]:
        raise ValueError("config changed after launch")
    rows, data = load_dev(receipt["corpus_root"], options["limit"], options["seed"],
                          gold=options["gold"], gold_sha256=options["gold_sha256"], config=config)
    if data != receipt["data"]:
        raise ValueError("dev corpus changed after launch")
    if options["checkpoint"]:
        if verify_checkpoint(options["checkpoint"], config, model_info) != receipt["checkpoint"]:
            raise ValueError("checkpoint changed after launch")
    if options["device"] == "cuda":
        check_cuda(config)
        check_environment()
    torch.manual_seed(options["seed"])
    torch.set_num_threads(options["threads"])
    load_start = time.perf_counter()
    model_files = {}
    if config["method"] == "qwen_sft":
        from huggingface_hub import snapshot_download
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        snapshot = snapshot_download(model_info["repo_id"], revision=model_info["revision"],
                                     allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])
        tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True,
                                                    trust_remote_code=False, device_map={"": 0},
                                                    quantization_config=quant, torch_dtype=torch.bfloat16,
                                                    attn_implementation=config.get("attention_implementation", "eager"))
        model = prepare_frozen_qwen_base(model, training=False)
        if options["checkpoint"]:
            model = PeftModel.from_pretrained(model, options["checkpoint"], is_trainable=False)
        model.eval()
        system, prompt_proof = prediction_prompt(receipt["corpus_root"], options)
        if prompt_proof != receipt["prompt"]:
            raise ValueError("system prompt changed after launch")
        write_json(output / "prompt-receipt.json", prompt_proof)
        model_files = {str(p.relative_to(snapshot)): sha256(p)
                       for p in sorted(Path(snapshot).rglob("*")) if p.is_file()}

        def infer(value):
            policy = task_contract(config)[0] == "candidate_policy"
            text = value["text"] if policy else value
            payload = policy_input(value, options["oracle_policy_diagnostic"]) if policy else text
            inputs = qwen_inputs(tokenizer, payload, system, options["max_input_tokens"]).to("cuda:0")
            with torch.inference_mode():
                generated = model.generate(
                    **inputs, do_sample=False, num_beams=1, use_cache=True,
                    max_new_tokens=options["max_new_tokens"], pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )[0, inputs["input_ids"].shape[-1]:].tolist()
            stopped = bool(generated and generated[-1] == tokenizer.eos_token_id)
            completion = tokenizer.decode(generated[:-1] if stopped else generated,
                                          skip_special_tokens=False)
            result = apply_policy(text, value["candidates"], completion) if policy else decode_completion(
                text, completion, task_contract(config)[1])
            result["completion"] = completion
            result.update(input_tokens=inputs["input_ids"].shape[-1], output_tokens=len(generated),
                          stopped_with_eos=stopped, generation_hit_limit=(not stopped and
                          len(generated) == options["max_new_tokens"]))
            return result
    elif config["method"] == "mmbert":
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        from privacy_gateway.research.encoder import label_maps, predict_document

        if not options["checkpoint"]:
            raise ValueError("mmBERT requires a trained BIO checkpoint; random head is not a frozen baseline")
        tokenizer = AutoTokenizer.from_pretrained(options["checkpoint"], local_files_only=True,
                                                  use_fast=True, trust_remote_code=False)
        model = AutoModelForTokenClassification.from_pretrained(
            options["checkpoint"], local_files_only=True, trust_remote_code=False, weights_only=True,
            attn_implementation=config["attention_implementation"], reference_compile=False,
            torch_dtype=torch.float32,
        ).to(options["device"]).eval()
        if model.config.id2label != label_maps()[0]:
            raise ValueError("encoder checkpoint BIO label map mismatch")
        model_files = receipt["checkpoint"]["files"]

        def infer(text):
            return predict_document(model, tokenizer, text, device=options["device"],
                                    max_length=config["max_seq_length"], stride=config["window_stride"],
                                    precision=config["precision"])
    else:
        from gliner import GLiNER

        base = options["base_model"]
        if not base:
            raise ValueError("GLiNER requires --base-model for immutable base provenance")
        manifest = verify_model(base)
        if (manifest.get("revision") != model_info["revision"]
                or manifest.get("encoder_revision") != model_info["encoder_revision"]):
            raise ValueError("GLiNER base/encoder revision mismatch")
        if sha256(Path(base) / "manifest.json") != receipt["base_model_manifest_sha256"]:
            raise ValueError("GLiNER base changed after launch")
        model = GLiNER.from_pretrained(options["checkpoint"] or base, local_files_only=True, strict=True)
        model.to(options["device"])
        model.eval()
        model_files = manifest["files"]
        canonical = {value: key for key, value in TRAIN_LABELS.items()}

        def infer(text):
            tokens = gliner_no_truncation(model, text)
            with torch.inference_mode():
                predicted = model.predict_entities(text, list(TRAIN_LABELS.values()),
                                                   flat_ner=True, multi_label=False,
                                                   threshold=options["threshold"])
            spans = [{"start": int(span["start"]), "end": int(span["end"]),
                      "label": canonical[span["label"]]} for span in predicted]
            validate_spans(text, spans, duplicates=True)
            return {"spans": spans, "parse_error": None, "input_tokens": tokens}

    load_seconds = time.perf_counter() - load_start
    write_json(output / "model-inputs.json", {"model": model_info, "files": model_files})

    def synchronize():
        if options["device"] == "cuda":
            torch.cuda.synchronize()

    if (config["method"] == "qwen_sft" and task_contract(config)[0] == "span_extraction"
            and options.get("batch_size", 1) > 1):
        result = batch_extract(rows, tokenizer, model, system, options, output / "predictions.partial.jsonl")
    else:
        result = predict_rows(rows, infer, synchronize, output / "predictions.partial.jsonl", options["warmup"],
                              row_aware=task_contract(config)[0] == "candidate_policy")
    result.update(load_seconds=load_seconds, model_training_executed=False,
                  device=options["device"], cuda_synchronized=options["device"] == "cuda")
    if options["device"] == "cuda":
        result["peak_cuda_bytes"] = torch.cuda.max_memory_allocated()
    write_json(output / "inference-result.json", result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--config")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--corpus-root")
    source.add_argument("--gold", help="Standalone canonical dev JSONL[.gz], including archived original dev")
    parser.add_argument("--gold-sha256")
    parser.add_argument("--system-prompt-file", default=str(ROOT / "training/system-prompt.txt"))
    parser.add_argument("--split", choices=["dev"])
    parser.add_argument("--output")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--baseline", action="store_true")
    mode.add_argument("--checkpoint")
    parser.add_argument("--base-model")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, choices=[42, 43, 44], default=DATA_SELECTION_SEED,
                        help="Fixed default data selection seed; paired predictions must use the same value")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch-size", type=int, choices=range(1,17), default=int(os.environ.get("PRIVACY_INFER_BATCH", "1")))
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--max-input-tokens", type=int, default=1536)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--max-wall-seconds", type=int, default=1800)
    parser.add_argument("--hourly-rate-usd", type=float)
    parser.add_argument("--oracle-policy-diagnostic", action="store_true")
    args = parser.parse_args(argv)
    if args.worker:
        inference_worker(args.worker)
        return
    if not all((args.config, args.output, args.split)) or not (args.corpus_root or args.gold) or not (
        args.baseline or args.checkpoint
    ):
        parser.error("config, corpus-root or hashed gold, split=dev, output and baseline/checkpoint required")
    if (not 1 <= args.batch_size <= 16 or args.limit < 0 or not 1 <= args.threads <= 16 or not 0 <= args.warmup <= 20
            or not 1 <= args.max_wall_seconds <= 86400 or not 1 <= args.max_new_tokens <= 2048
            or not 1 <= args.max_input_tokens <= 32768 or not math.isfinite(args.threshold)
            or not 0 < args.threshold < 1):
        parser.error("invalid inference resource/generation limits")
    output = Path(args.output).resolve()
    corpus = Path(args.corpus_root).resolve() if args.corpus_root else None
    if corpus and output.is_relative_to(corpus):
        raise ValueError("prediction output must be outside the immutable corpus")
    output.mkdir(parents=True, exist_ok=False)
    receipt = {"schema_version": 1, "status": "running", "started_unix": time.time(),
               "output": str(output), "corpus_root": str(corpus) if corpus else None,
               "config_path": str(Path(args.config).resolve()),
               "options": vars(args), "generation": {"do_sample": False, "num_beams": 1,
               "enable_thinking": False, "input_truncation": False},
               "python": sys.version, "prediction_source_sha256": sha256(__file__)}
    rows, failure, policy = None, None, False
    receipt_path = output / "receipt.json"
    try:
        config, model_info = load_config(args.config)
        args.config_schema_version = config["schema_version"]
        task, args.representation = task_contract(config)
        policy = task == "candidate_policy"
        receipt.update(config=config, model=model_info, config_sha256=sha256(args.config), source=source_receipt(),
                       recipe=runtime_recipe(config), comparison_path="candidate_policy" if policy else "raw_model",
                       policy_evaluation="oracle_diagnostic" if args.oracle_policy_diagnostic else "blind_proposals")
        if config["method"] == "qwen_sft":
            receipt["qwen_base_precision_policy"] = QWEN_BASE_PRECISION_POLICY
        rows, receipt["data"] = load_dev(corpus, args.limit, args.seed,
                                         gold=args.gold, gold_sha256=args.gold_sha256, config=config)
        with (output / "gold.jsonl").open("x", encoding="utf-8") as gold:
            for row in rows:
                gold.write(json.dumps(row, ensure_ascii=False) + "\n")
        receipt["gold_sha256"] = sha256(output / "gold.jsonl")
        if config["method"] == "mmbert" and not args.checkpoint:
            raise ValueError("mmBERT requires a trained BIO checkpoint; random head is not a frozen baseline")
        if args.checkpoint:
            args.checkpoint = str(Path(args.checkpoint).resolve())
            receipt["checkpoint"] = verify_checkpoint(args.checkpoint, config, model_info)
        if config["method"] == "qwen_sft" and args.device != "cuda":
            raise RuntimeError("Qwen candidate/baseline inference uses the same CUDA NF4 path")
        if config["method"] == "qwen_sft":
            _, receipt["prompt"] = prediction_prompt(corpus, vars(args))
        if config["method"] == "gliner":
            if not args.base_model:
                raise ValueError("GLiNER requires --base-model")
            args.base_model = str(Path(args.base_model).resolve())
            verify_model(args.base_model)
            receipt["base_model_manifest_sha256"] = sha256(Path(args.base_model) / "manifest.json")
        if args.device == "cuda":
            receipt["gpu"] = check_cuda(config)
            receipt["environment"] = check_environment()
            receipt["budget"] = estimated_budget(dict(config, max_wall_seconds=args.max_wall_seconds),
                                                   args.hourly_rate_usd)
        else:
            packages = ("torch", "transformers", "tokenizers") + (("gliner",) if config["method"] == "gliner" else ())
            receipt["environment"] = {p: importlib.metadata.version(p) for p in packages}
            if any(receipt["environment"][p].split("+")[0] != EXPECTED[p] for p in packages):
                raise RuntimeError("CPU inference requires pinned model/tokenizer dependencies")
            receipt["recipe"]["effective_precision"] = "fp32"
        receipt["options"] = vars(args)
        write_json(receipt_path, receipt)
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", ""),
                   TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_TELEMETRY="1")
        lock = gpu_job_lock() if args.device == "cuda" else contextlib.nullcontext()
        with lock:
            run_watchdog([sys.executable, str(Path(__file__).resolve()), "--worker", str(receipt_path)],
                         output, args.max_wall_seconds, env)
        receipt["result"] = json.loads((output / "inference-result.json").read_text())
        receipt["status"] = "complete"
    except BaseException as exc:
        failure = f"run_aborted: {type(exc).__name__}: {exc}"
        receipt.update(status="failed", error=failure)
        raise
    finally:
        if rows is not None:
            receipt["completion"] = finalize_predictions(rows, output / "predictions.partial.jsonl",
                                                          output / "predictions.jsonl", failure, policy=policy)
            receipt["predictions_sha256"] = sha256(output / "predictions.jsonl")
            if receipt["completion"]["missing_worker_records"] and receipt["status"] == "complete":
                receipt.update(status="failed", error="worker failed to return every requested id")
        receipt["finished_unix"] = time.time()
        write_json(receipt_path, receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
