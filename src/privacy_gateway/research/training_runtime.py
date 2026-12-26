"""Bounded one-GPU research runner. Imports ML libraries only after data checks."""

import argparse
import contextlib
import fcntl
import gzip
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
import re
import signal
import subprocess
import sys
import tempfile
import time
import tomllib
import unicodedata
from collections import Counter
from pathlib import Path

from ..assets import sha256, verify_model
from .policy import ORACLE_ORIGINS, parse_policy, policy_payload, policy_target, validate_candidates
from .policy import apply_policy as apply_policy
from .representation import GROUND_SYSTEM, POLICY_SYSTEM, decode_target
from .rewards import validate_spans
from .selection import selection_receipt, stratified_rows, validate_review_receipt
from .sources import TRAIN_LABELS

ROOT = Path(__file__).resolve().parents[3]
DATA_SELECTION_SEED = 42
QWEN_BASE_PRECISION_POLICY = "nf4-bf16-compute-frozen-nonquantized-fp32-v1"
OFFSET_ABLATION_SYSTEM = (
    GROUND_SYSTEM.split("Return only a JSON ", 1)[0]
    + "Return only a JSON array of objects with exactly start, end, and label. "
    "start is the zero-based start and end is the exclusive end in Python Unicode code points "
    "of the exact entity surface in the original unchanged input. Do not normalize the input. "
    + GROUND_SYSTEM[GROUND_SYSTEM.index("Return [] when"):]
)
EXPECTED = {
    "torch": "2.8.0", "transformers": "4.51.0", "gliner": "0.2.22",
    "peft": "0.15.2", "accelerate": "1.6.0", "bitsandbytes": "0.47.0",
    "huggingface-hub": "0.36.0", "tokenizers": "0.21.1",
    "safetensors": "0.6.2", "sentencepiece": "0.2.1", "numpy": "2.2.6",
    "matplotlib": "3.10.7",
}
FIELDS = {
    "schema_version", "method", "model", "stage", "seed", "max_steps", "train_rows",
    "dev_rows", "batch_size", "gradient_accumulation", "learning_rate", "max_seq_length",
    "eval_steps", "save_steps", "max_wall_seconds", "min_free_vram_gib",
    "budget_cap_usd", "reserve_usd", "spent_usd", "lora_r", "lora_alpha", "lora_dropout",
    "max_words", "overlap_words", "max_rejection_fraction",
}
V2_FIELDS = {
    "task_type", "representation", "precision", "attention_implementation",
    "encoder_learning_rate", "head_learning_rate", "training_objective", "epochs",
    "run_purpose", "window_stride", "dev_selection",
}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def load_config(path):
    config = json.loads(Path(path).read_text())
    version = config.get("schema_version")
    optional = {"data_order_seed"} if version == 2 and config.get("method") == "qwen_sft" else set()
    if "data_order_seed" in config and (type(config["data_order_seed"]) is not int
                                        or config["data_order_seed"] not in (42, 43, 44)):
        raise ValueError("invalid data order seed")
    if version not in {1, 2} or set(config) - optional != (FIELDS if version == 1 else FIELDS | V2_FIELDS):
        raise ValueError("config fields do not match declared schema_version")
    if config["method"] not in ({"qwen_sft", "gliner"} if version == 1 else {
        "qwen_sft", "gliner", "mmbert"
    }):
        raise ValueError("unsupported training method; GRPO remains planned")
    if config["stage"] not in {"smoke", "pilot-1k", "pilot-5k", "full", "optional"}:
        raise ValueError("unknown experiment stage")
    if config["seed"] not in {42, 43, 44}:
        raise ValueError("seed must be one of 42,43,44")
    for key in ("max_steps", "train_rows", "dev_rows", "batch_size", "gradient_accumulation",
                "max_seq_length", "eval_steps", "save_steps", "max_wall_seconds", "lora_r",
                "lora_alpha", "max_words", "overlap_words"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("learning_rate", "min_free_vram_gib", "budget_cap_usd", "reserve_usd",
                "spent_usd", "lora_dropout", "max_rejection_fraction"):
        value = config[key]
        if type(value) not in {int, float} or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be a finite nonnegative number")
    ceiling = 99 if version == 1 else 199
    if not 0 < config["budget_cap_usd"] <= ceiling:
        raise ValueError(f"total estimate cap must be at most USD {ceiling}")
    if version == 2:
        task_contract(config)
        if config["reserve_usd"] < 30:
            raise ValueError("revised study requires at least USD 30 unallocated reserve")
        if config["precision"] not in {"fp32", "bf16"} or config[
            "attention_implementation"
        ] not in {"eager", "sdpa"}:
            raise ValueError("unsupported precision or attention implementation")
        if config["method"] == "qwen_sft" and config["precision"] != "bf16":
            raise ValueError("Qwen NF4 requires BF16 compute")
        if config["method"] == "gliner" and config["attention_implementation"] != "eager":
            raise ValueError("pinned GLiNER mDeBERTa supports eager attention only")
        for key in ("encoder_learning_rate", "head_learning_rate"):
            value = config[key]
            if type(value) not in {int, float} or not math.isfinite(value) or not 0 < value < 1:
                raise ValueError(f"invalid {key}")
        if (config["training_objective"] not in {"fixed_steps", "epochs"}
                or type(config["epochs"]) is not int or config["epochs"] < 1):
            raise ValueError("invalid training objective or epochs")
        if config["run_purpose"] not in {"engineering_smoke", "exploratory", "scientific_selection"}:
            raise ValueError("invalid run purpose")
        if config["run_purpose"] == "engineering_smoke" and config["stage"] != "smoke":
            raise ValueError("engineering smoke requires the bounded smoke stage")
        if config["dev_selection"] not in {"language_balanced", "frozen_loss"}:
            raise ValueError("invalid development selection strategy")
        if type(config["window_stride"]) is not int or not 0 <= config["window_stride"] < (
            config["max_seq_length"] - 2
        ):
            raise ValueError("invalid encoder stride")
    if not 0 < config["learning_rate"] < 1 or config["min_free_vram_gib"] <= 0:
        raise ValueError("invalid learning rate or VRAM gate")
    if not 0 <= config["lora_dropout"] < 1 or not 0 <= config["max_rejection_fraction"] < 1:
        raise ValueError("invalid dropout or rejection fraction")
    if not config["overlap_words"] < config["max_words"] <= 384:
        raise ValueError("invalid GLiNER window limits")
    if config["stage"] == "smoke" and config["max_steps"] != 20:
        raise ValueError("smoke requires exactly 20 optimizer steps")
    if config["max_wall_seconds"] > 24 * 3600:
        raise ValueError("one run is limited to 24 hours")
    lock = json.loads((ROOT / "training/model-lock.json").read_text())["models"]
    if config["model"] not in lock:
        raise ValueError("model is not revision-locked")
    expected_method = {"gliner": "gliner", "mmbert-small": "mmbert"}.get(config["model"], "qwen_sft")
    if config["method"] != expected_method:
        raise ValueError("model/method mismatch")
    if not re.fullmatch(r"[0-9a-f]{40}", lock[config["model"]]["revision"]):
        raise ValueError("model revision must be an immutable commit")
    return config, lock[config["model"]]


def task_contract(value):
    if value.get("schema_version", 2) == 1:
        return "span_extraction", "offsets"
    task, representation = value.get("task_type"), value.get("representation")
    if ((task == "span_extraction" and representation in {"grounded", "offsets"})
            or (task == "candidate_policy" and representation == "candidate_policy")):
        if value.get("method") in {"mmbert", "gliner"} and task != "span_extraction":
            raise ValueError("encoder training requires span_extraction")
        return task, representation
    raise ValueError("task_type and representation mismatch")


def runtime_recipe(config):
    task, representation = task_contract(config)
    return {"method": config["method"], "model": config["model"], "task_type": task,
            "representation": representation, "precision": config.get(
                "precision", "bf16" if config["method"] == "qwen_sft" else "fp32"),
            "attention_implementation": config.get("attention_implementation", "eager"),
            "training_objective": config.get("training_objective", "fixed_steps"),
            "run_purpose": config.get("run_purpose", "legacy_exploratory"),
            "scientific_selection_authorized": False,
            "quality_claim": False}


def safe_path(root, relative):
    if not isinstance(relative, str) or "\\" in relative:
        raise ValueError("manifest path must be a portable relative path")
    path = Path(relative)
    if path.is_absolute() or any(part in {"..", ".", ""} for part in relative.split("/")):
        raise ValueError("unsafe manifest relative path")
    if any(word in relative.lower() for word in ("calibration", "public_eval", "holdout", "test")):
        raise ValueError("held-out data is forbidden in training manifest")
    root = Path(root).resolve()
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError("manifest symlink escapes corpus root")
    return resolved


def read_jsonl(path):
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for line in source:
            yield json.loads(line)


def audit_corpus(root, method, train_limit=None, *, config=None):
    root = Path(root).resolve()
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema_version") not in {1, 2} or set(manifest.get("labels", [])) != set(TRAIN_LABELS):
        raise ValueError("corpus schema or label taxonomy mismatch")
    if config is not None and config["schema_version"] != manifest["schema_version"]:
        raise ValueError("config and corpus schema versions differ; legacy replay is separate")
    task, representation = task_contract(manifest)
    if manifest["schema_version"] == 2 and (not isinstance(
        manifest.get("annotation_guideline_version"), str
    ) or not manifest["annotation_guideline_version"]):
        raise ValueError("new corpus requires a versioned annotation guideline")
    if config is not None and task_contract(config) != (task, representation):
        raise ValueError("config task/representation differs from corpus manifest")
    if method in {"mmbert", "gliner"} and task != "span_extraction":
        raise ValueError("encoder training rejects candidate_policy corpus")
    entries = manifest.get("files")
    if not isinstance(entries, dict) or not entries:
        raise ValueError("corpus files manifest is missing")
    nontraining = {
        "reports/exclusions.jsonl.gz": ("none", "exclusion_log"),
        "reports/near-duplicate-review.jsonl.gz": ("train_dev_review", "near_duplicate_review"),
        "review/index.html": ("train_dev_review", "html_review"),
        "review/samples.jsonl.gz": ("train_dev_review", "canonical_review"),
        "review/receipt.pending.json": ("none", "human_review_receipt"),
        "reports/selection.json": ("train_dev_review", "selection_receipts"),
        "reports/components.jsonl.gz": ("train_dev_review", "component_report"),
    }
    verified_noninputs = {}
    for name, metadata in entries.items():
        path = safe_path(root, name)
        if not isinstance(metadata, dict):
            raise ValueError("manifest metadata must be an object")
        if metadata.get("split") not in {"train", "dev"}:
            if nontraining.get(name) != (metadata.get("split"), metadata.get("format")):
                raise ValueError("only train/dev inputs and known nontraining reports are permitted")
            if sha256(path) != metadata.get("sha256"):
                raise ValueError("nontraining report integrity mismatch")
            verified_noninputs[name] = metadata["sha256"]
        if not re.fullmatch(r"[0-9a-f]{64}", metadata.get("sha256", "")):
            raise ValueError("invalid corpus digest")
    family = "qwen" if method == "qwen_sft" else "canonical"
    selected, report = {}, {}
    identities = {}
    system_prompts = set()
    group_keys = ("group_id", "identity_group") + (("identity_component", "scenario_family")
                                                  if manifest["schema_version"] == 2 else ())
    groups = {key: {} for key in (*group_keys, "normalized_text")}
    unknown_identity = {}
    for split in ("train", "dev"):
        name = f"{family}/{split}.jsonl.gz"
        if name not in entries or entries[name]["split"] != split:
            raise ValueError(f"missing {split} corpus file")
        expected_format = "qwen_sft" if family == "qwen" else "canonical"
        if entries[name].get("format") != expected_format:
            raise ValueError(f"unexpected corpus format: {name}")
        path = safe_path(root, name)
        digest = sha256(path)
        if digest != entries[name]["sha256"]:
            raise ValueError(f"corpus hash mismatch: {name}")
        rows = list(read_jsonl(path))
        if not rows or len(rows) != entries[name]["rows"]:
            raise ValueError(f"corpus row count mismatch: {name}")
        seen = set()
        split_groups = {key: set() for key in groups}
        unknown_identity[split] = 0
        for row in rows:
            if not isinstance(row.get("id"), str) or row["id"] in seen:
                raise ValueError("missing or duplicate example id")
            seen.add(row["id"])
            if manifest["schema_version"] == 2 and (
                row.get("schema_version", 2) != 2 or row.get("task_type") != task
                or row.get("representation") != representation
            ):
                raise ValueError("row task/representation differs from corpus manifest")
            spans = row.get("gold_spans") if family == "qwen" else row.get("spans")
            normalized = [{k: s[k] for k in ("start", "end", "label")} for s in spans]
            validate_spans(row["text"], normalized)
            if task == "candidate_policy":
                validate_candidates(row["text"], row["candidates"])
                required = [{k: s[k] for k in ("start", "end", "label")}
                            for s in row["required_mask_spans"]]
                if sorted(validate_spans(row["text"], required)) != sorted(
                    validate_spans(row["text"], normalized)
                ):
                    raise ValueError("policy gold differs from required masking spans")
                validate_spans(row["text"], [{k: s[k] for k in ("start", "end", "label")}
                                              for s in row["entity_spans"]])
                if not row.get("candidate_origin") or not isinstance(row.get("proposer"), dict):
                    raise ValueError("policy candidates require proposer provenance")
            if row.get("label_scope") != "all_target_labels" or set(
                row.get("annotated_labels", [])
            ) != set(TRAIN_LABELS):
                raise ValueError("core training requires all target labels annotated")
            if row.get("split") != split:
                raise ValueError("row split contradicts corpus manifest")
            for key in group_keys:
                if key == "identity_group" and row.get(key) is None:
                    if str(row.get("source", "")).startswith(("local-fictional-", "local-developer-synthetic-")):
                        raise ValueError("synthetic identity_group must be declared")
                    unknown_identity[split] += 1
                    continue
                if not isinstance(row.get(key), str) or not row[key]:
                    raise ValueError(f"missing {key}")
                split_groups[key].add(row[key])
            normalized_text = " ".join(unicodedata.normalize("NFKC", row["text"]).casefold().split())
            split_groups["normalized_text"].add(hashlib.sha256(normalized_text.encode()).hexdigest())
            if family == "qwen":
                validate_messages(row)
                system_prompts.add(row["messages"][0]["content"])
        selected[split] = rows
        identities[split] = seen
        for key in groups:
            groups[key][split] = split_groups[key]
        report[name] = {"sha256": digest, "rows": len(rows), "split": split,
                        "format": entries[name].get("format")}
    if identities["train"] & identities["dev"]:
        raise ValueError("train/dev example id leakage")
    if family == "qwen" and len(system_prompts) != 1:
        raise ValueError("training and inference require one shared versioned system prompt")
    for key, split_groups in groups.items():
        if split_groups["train"] & split_groups["dev"]:
            raise ValueError(f"train/dev {key} leakage")
    selection = None
    if train_limit is not None:
        subset_size = max(1000, train_limit)
        subset_name = f"subsets/core-{subset_size}.jsonl.gz"
        if subset_name in entries:
            metadata = entries[subset_name]
            subset_path = safe_path(root, subset_name)
            if (metadata.get("split") != "train" or metadata.get("format") != "canonical_subset"
                    or sha256(subset_path) != metadata["sha256"]):
                raise ValueError("canonical pilot subset integrity mismatch")
            subset = list(read_jsonl(subset_path))
            ids = [row["id"] for row in subset]
            if len(ids) != metadata["rows"] or len(set(ids)) != len(ids):
                raise ValueError("canonical pilot subset count/duplicate mismatch")
            by_id = {row["id"]: row for row in selected["train"]}
            if not set(ids) <= by_id.keys() or not ids:
                raise ValueError("canonical pilot subset contains non-training examples")
            selected["train"] = [by_id[identifier] for identifier in ids]
            selection = {"subset": subset_name, "sha256": metadata["sha256"], "rows": len(ids)}
        elif train_limit >= 1000:
            raise ValueError("balanced canonical pilot/full subset is missing")
    dev_selection = None
    if config is not None and config.get("dev_selection") == "frozen_loss":
        name = "subsets/loss-dev.jsonl.gz"
        metadata = entries.get(name, {})
        path = safe_path(root, name)
        if (metadata.get("split") != "dev" or metadata.get("format") != "canonical_subset"
                or sha256(path) != metadata.get("sha256")):
            raise ValueError("frozen loss-dev selection integrity mismatch")
        subset = list(read_jsonl(path))
        identifiers = [row["id"] for row in subset]
        by_id = {row["id"]: row for row in selected["dev"]}
        if (not identifiers or len(identifiers) != metadata["rows"]
                or len(set(identifiers)) != len(identifiers) or not set(identifiers) <= by_id.keys()):
            raise ValueError("frozen loss-dev selection IDs mismatch")
        selected["dev"] = [by_id[identifier] for identifier in identifiers]
        dev_selection = {"file": name, "sha256": metadata["sha256"], "rows": len(identifiers)}
    return selected, {"manifest_sha256": sha256(manifest_path), "files": report,
                      "selection": selection,
                      "schema_version": manifest["schema_version"], "task_type": task,
                      "representation": representation, "dev_selection": dev_selection,
                      "annotation_guideline_version": manifest.get("annotation_guideline_version"),
                      "system_prompt_sha256": hashlib.sha256(next(iter(system_prompts)).encode()).hexdigest()
                      if system_prompts else None,
                      "verified_nontraining_reports": verified_noninputs,
                      "unknown_legacy_identity_groups": unknown_identity,
                      "legacy_identity_disjointness_certified": not any(unknown_identity.values())}


def validate_messages(row):
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) != 3:
        raise ValueError("SFT requires system/user/assistant messages")
    if [m.get("role") for m in messages] != ["system", "user", "assistant"]:
        raise ValueError("SFT message roles are invalid")
    if not all(isinstance(m.get("content"), str) for m in messages):
        raise ValueError("SFT content must be text")
    task, representation = task_contract(row) if "task_type" in row else ("span_extraction", "offsets")
    expected_system = {"grounded": GROUND_SYSTEM, "candidate_policy": POLICY_SYSTEM}.get(representation)
    if representation == "offsets" and "task_type" in row and row.get("schema_version", 2) == 2:
        expected_system = OFFSET_ABLATION_SYSTEM
    if expected_system is not None and messages[0]["content"] != expected_system:
        raise ValueError("SFT system prompt differs from versioned representation contract")
    expected_user = policy_payload(row["text"], row["candidates"]) if task == "candidate_policy" else row["text"]
    if messages[1]["content"] != expected_user:
        raise ValueError("user content differs from original Unicode text")
    if task == "candidate_policy":
        if row.get("candidate_origin") not in ORACLE_ORIGINS or row.get("proposer", {}).get("uses_gold") is not True:
            raise ValueError("policy SFT requires declared oracle training candidates")
        parsed = parse_policy(row["text"], row["candidates"], messages[2]["content"])
        expected = policy_target(row["text"], row["candidates"], row["gold_spans"])
        if parsed["decisions"] != expected or parsed["hard_mask_overrides"]:
            raise ValueError("assistant policy target differs from gold decisions")
        return
    decoded = decode_target(row["text"], messages[2]["content"], representation)
    parsed = [(s["start"], s["end"], s["label"]) for s in decoded]
    gold = validate_spans(row["text"], row["gold_spans"])
    if len(set(parsed)) != len(parsed) or sorted(parsed) != sorted(gold):
        raise ValueError("assistant target differs from gold spans")


def encode_sft(row, tokenizer, max_length):
    """Use exactly the inference prefix; never truncate text or its offsets."""
    validate_messages(row)
    prefix = tokenizer.apply_chat_template(
        row["messages"][:2], tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    if not tokenizer.eos_token:
        raise ValueError("tokenizer lacks EOS token")
    full = prefix + row["messages"][2]["content"] + tokenizer.eos_token
    encoded = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True,
                        truncation=False)
    ids, offsets = encoded["input_ids"], encoded["offset_mapping"]
    if len(ids) > max_length:
        raise ValueError("sequence_exceeds_limit_no_truncation")
    labels = []
    for token, (start, end) in zip(ids, offsets):
        if start < len(prefix) < end:
            raise ValueError("token_crosses_assistant_boundary")
        labels.append(token if start >= len(prefix) and end > start else -100)
    if not any(value != -100 for value in labels):
        raise ValueError("assistant_has_no_supervised_tokens")
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}


def padded_batch(examples, pad_token_id, device):
    import torch

    width = max(len(row["input_ids"]) for row in examples)
    result = {}
    for key, pad in (("input_ids", pad_token_id), ("attention_mask", 0), ("labels", -100)):
        result[key] = torch.tensor([row[key] + [pad] * (width - len(row[key]))
                                    for row in examples], dtype=torch.long, device=device)
    return result


def estimated_budget(config, hourly_rate):
    if type(hourly_rate) not in {int, float} or not math.isfinite(hourly_rate) or hourly_rate <= 0:
        raise ValueError("supply a finite positive caller hourly rate with --hourly-rate-usd")
    compute = hourly_rate * config["max_wall_seconds"] / 3600
    total = compute + config["spent_usd"] + config["reserve_usd"]
    if total > config["budget_cap_usd"]:
        raise ValueError("estimated run plus spent/reserve exceeds the configured study cap")
    return {"caller_hourly_rate_usd": hourly_rate, "max_compute_estimate_usd": compute,
            "total_with_spent_and_reserve_usd": total, "cap_usd": config["budget_cap_usd"],
            "billing_control": False,
            "limitation": "Estimate only; no provider billing, rental, storage or shutdown API."}


def check_cuda(config):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; candidate training is forbidden on CPU/MPS")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("expose exactly one GPU with CUDA_VISIBLE_DEVICES")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16-capable CUDA device required")
    free, total = torch.cuda.mem_get_info(0)
    if free < config["min_free_vram_gib"] * 1024**3:
        raise RuntimeError("insufficient free CUDA VRAM for this config")
    return {"name": torch.cuda.get_device_name(0), "free_bytes": free, "total_bytes": total,
            "cuda": torch.version.cuda}


def check_environment():
    versions = {}
    if platform.system() != "Linux" or sys.version_info[:2] != (3, 12):
        raise RuntimeError("execution requires isolated Linux Python 3.12 training environment")
    locked = tomllib.loads((ROOT / "training/uv.lock").read_text())
    expected_versions = {p["name"]: p["version"] for p in locked["package"]
                         if "registry" in p.get("source", {})}
    if not EXPECTED.items() <= expected_versions.items():
        raise RuntimeError("training direct pins disagree with lockfile")
    for package, expected in expected_versions.items():
        installed = importlib.metadata.version(package)
        if installed.split("+")[0] != expected:
            raise RuntimeError(f"training dependency mismatch: {package} {installed} != {expected}")
        versions[package] = installed
    return versions


@contextlib.contextmanager
def gpu_job_lock(path=None):
    path = Path(path or Path(tempfile.gettempdir()) / f"local-privacy-gpu-{os.getuid()}.lock")
    with path.open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("another Local Privacy GPU job holds the lock") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def run_watchdog(command, output, timeout, env=None):
    """Bound downloads, training, validation and reload; kill the process group."""
    with (Path(output) / "worker.log").open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True, env=env, cwd=ROOT)
        try:
            returncode = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            signal_process_group(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            raise TimeoutError("wall-clock limit reached; worker group terminated") from exc
        finally:
            # A reaped leader does not imply its process group is gone. Always
            # kill residual descendants, including on failure and interruption.
            signal_process_group(process.pid, signal.SIGKILL)
            process.wait(timeout=5)
    if returncode:
        raise RuntimeError(f"worker failed with exit code {returncode}; inspect worker.log")


def signal_process_group(process_group, signum):
    try:
        os.killpg(process_group, signum)
    except ProcessLookupError:
        pass


def source_receipt():
    paths = sorted((ROOT / "src/privacy_gateway/research").glob("*.py"))
    paths += [ROOT / "scripts/run_training.py", ROOT / "src/privacy_gateway/assets.py",
              ROOT / "src/privacy_gateway/__init__.py",
              ROOT / "training/predict.py", ROOT / "training/system-prompt.txt",
              ROOT / "training/pyproject.toml",
              ROOT / "training/uv.lock", ROOT / "training/model-lock.json"]
    files = {str(p.relative_to(ROOT)): sha256(p) for p in paths}
    commit = None
    try:
        top = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=ROOT, capture_output=True, text=True)
        if top.returncode == 0 and Path(top.stdout.strip()).resolve() == ROOT.resolve():
            git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
            if git.returncode == 0:
                commit = git.stdout.strip() or None
    except OSError:
        pass
    return {"commit": commit, "source_scope": "git_checkout_and_content_hashes" if commit else "content_hashes_only",
            "files": files,
            "sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()}


def select_rows(rows, config, split):
    if config.get("schema_version") == 2:
        return stratified_rows(rows, config["train_rows"] if split == "train" else config["dev_rows"])
    rows = sorted(rows, key=lambda row: row["id"])
    random.Random(DATA_SELECTION_SEED).shuffle(rows)
    return rows[:config["train_rows"] if split == "train" else config["dev_rows"]]


def prepare_qwen(rows, config, tokenizer, output):
    data, report = {}, {}
    for split in ("train", "dev"):
        selected = select_rows(rows[split], config, split)
        encoded, rejected, accepted = [], [], []
        for row in selected:
            try:
                encoded.append({**encode_sft(row, tokenizer, config["max_seq_length"]),
                                "id": row["id"], "document_id": row["id"], "window_count": 1})
                accepted.append(row)
            except ValueError as exc:
                rejected.append({"id": row["id"], "reason": str(exc)})
        report[split] = {"source_rows": len(selected), "accepted_rows": len(encoded),
                         "rejected": rejected,
                         "max_tokens": max((len(x["input_ids"]) for x in encoded), default=0),
                         "assistant_tokens": sum(sum(v != -100 for v in x["labels"])
                                                 for x in encoded),
                         "before": row_statistics(selected), "after": row_statistics(accepted)}
        data[split] = encoded
    write_json(Path(output) / "preparation.json", report)
    for split, detail in report.items():
        if not data[split] or len(detail["rejected"]) / detail["source_rows"] > config[
            "max_rejection_fraction"
        ]:
            raise ValueError(f"{split} rejected too many examples; inspect preparation.json")
    return data


def row_statistics(rows):
    labels, languages = Counter(), Counter()
    for row in rows:
        languages[row.get("language", "unknown")] += 1
        labels.update(s["label"] for s in row.get("gold_spans", row.get("spans", [])))
    identifiers = sorted(row["id"] for row in rows)
    return {"documents": len(rows), "languages": dict(sorted(languages.items())),
            "data_selection_seed": DATA_SELECTION_SEED,
            "selected_ids": identifiers,
            "selected_ids_sha256": hashlib.sha256(json.dumps(identifiers).encode()).hexdigest(),
            "span_labels": dict(sorted(labels.items()))}


def prepare_gliner(rows, config, model, output):
    from .train import convert

    data, report = {}, {}
    for split in ("train", "dev"):
        selected = select_rows(rows[split], config, split)
        converted, rejected, accepted = [], [], []
        for row in selected:
            try:
                windows = convert(row, model.data_processor.words_splitter,
                                  model.config.max_width, config["max_words"], config["overlap_words"])
                converted.extend({**window, "document_id": row["id"], "window_count": len(windows)}
                                 for window in windows)
                accepted.append(row)
            except ValueError as exc:
                rejected.append({"id": row["id"], "reason": str(exc)})
        data[split] = converted
        report[split] = {"source_rows": len(selected), "windows": len(converted),
                         "rejected": rejected, "reasons": dict(Counter(x["reason"]
                                                                        for x in rejected)),
                         "before": row_statistics(selected), "after": row_statistics(accepted)}
    write_json(Path(output) / "preparation.json", report)
    for split, detail in report.items():
        if not data[split] or len(detail["rejected"]) / detail["source_rows"] > config[
            "max_rejection_fraction"
        ]:
            raise ValueError(f"{split} rejected too many examples; inspect preparation.json")
    return data


def prepare_encoder(rows, config, tokenizer, output):
    from .encoder import encode_document

    data, report = {}, {}
    for split in ("train", "dev"):
        selected = select_rows(rows[split], config, split)
        converted, rejected, accepted = [], [], []
        for row in selected:
            try:
                converted.extend(encode_document(row, tokenizer, config["max_seq_length"],
                                                 config["window_stride"]))
                accepted.append(row)
            except ValueError as exc:
                rejected.append({"id": row["id"], "reason": str(exc)})
        data[split] = converted
        report[split] = {"source_rows": len(selected), "windows": len(converted),
                         "rejected": rejected, "reasons": dict(Counter(x["reason"] for x in rejected)),
                         "before": row_statistics(selected), "after": row_statistics(accepted),
                         "max_tokens": max((len(x["input_ids"]) for x in converted), default=0),
                         "alignment": "original_unicode_intersection_exact_trimmed_boundaries"}
    write_json(Path(output) / "preparation.json", report)
    for split, detail in report.items():
        if not data[split] or len(detail["rejected"]) / detail["source_rows"] > config[
            "max_rejection_fraction"
        ]:
            raise ValueError(f"{split} rejected too many examples; inspect preparation.json")
    return data


def review_gate(config, audit, rows, path=None):
    selected = select_rows(rows["dev"], config, "dev")
    result = {"required": config.get("run_purpose") == "scientific_selection",
              "authorized": False, "dev_selection": selection_receipt(selected) if all(
                  row.get("language") for row in selected
              ) else row_statistics(selected)}
    if result["required"] and not audit["annotation_guideline_version"]:
        raise ValueError("scientific selection requires a versioned annotation guideline")
    if path:
        receipt_path = Path(path).resolve()
        review = json.loads(receipt_path.read_text())
        validate_review_receipt(review, audit["manifest_sha256"], [row["id"] for row in selected],
                                guideline=audit["annotation_guideline_version"])
        result.update(authorized=True, receipt_path=str(receipt_path), receipt_sha256=sha256(receipt_path))
    if result["required"] and not result["authorized"]:
        raise ValueError("scientific selection requires a manifest/guideline/IDs-bound human review receipt")
    return result


def log_event(output, **event):
    event["unix"] = time.time()
    with (Path(output) / "metrics.jsonl").open("a") as stream:
        stream.write(json.dumps(event, allow_nan=False) + "\n")
    print(json.dumps(event, allow_nan=False), flush=True)


def autocast_context(model, precision):
    import torch

    if precision == "bf16" and next(model.parameters()).device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def fast_train(config):
    return os.environ.get("PRIVACY_FAST_TRAIN") == "1" and config.get("method") in {
        "qwen_sft", "mmbert"
    }


def eval_batch_size(config):
    if not fast_train(config):
        return 1
    return 2 if config["method"] == "qwen_sft" else 8


def supervised_count(row, causal):
    labels = row["labels"]
    return len(labels) - labels.count(-100) - int(causal and labels[0] != -100)


def batched_eval_loss(model, rows, collate, causal, precision, batch_size):
    """Both HF heads average over supervised tokens, never over padded width."""
    import torch

    losses, weights = [], []
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            examples = rows[start:start + batch_size]
            counts = [supervised_count(row, causal) for row in examples]
            if not all(counts):
                raise ValueError("validation row has no supervised tokens")
            batch = collate(examples)
            with autocast_context(model, precision):
                losses.append(model(**batch).loss)
            weights.append(sum(counts))
        if not weights:
            raise ValueError("validation has no supervised tokens")
        values = torch.stack(losses).tolist()
    if not all(map(math.isfinite, values)):
        raise RuntimeError("nonfinite dev loss")
    return sum(v * w for v, w in zip(values, weights, strict=True)) / sum(weights)


def evaluate_loss(model, rows, collate, *, gliner=False, causal=True, precision="fp32",
                  batch_size=1):
    import torch

    model.eval()
    if batch_size > 1 and not gliner:
        return batched_eval_loss(model, rows, collate, causal, precision, batch_size)
    numerator, denominator = 0.0, 0
    with torch.inference_mode():
        for row in rows:
            batch = collate([row])
            with autocast_context(model, precision):
                loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite dev loss")
            labels = batch.get("labels")
            weight = 1 if gliner else int((labels[:, 1:] if causal else labels).ne(-100).sum())
            numerator += float(loss) * weight
            denominator += weight
    if not denominator:
        raise ValueError("validation has no supervised tokens")
    return numerator / denominator


def optimizer_groups(model, config):
    if config.get("schema_version") != 2 or config["method"] == "qwen_sft":
        return [{"params": [p for p in model.parameters() if p.requires_grad],
                 "lr": config["learning_rate"], "group_name": "trainable"}]
    groups = {"encoder": [], "head": []}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            encoder = name.startswith("model.") if config["method"] == "mmbert" else (
                "token_rep_layer" in name or "labels_encoder" in name
            )
            groups["encoder" if encoder else "head"].append(parameter)
    if not all(groups.values()):
        raise ValueError("differential optimizer requires nonempty encoder and head parameter groups")
    return [{"params": parameters, "lr": config[f"{name}_learning_rate"], "group_name": name}
            for name, parameters in groups.items()]


def fit(model, data, config, output, collate, save_checkpoint, *, gliner=False, causal=True):
    import torch

    output = Path(output)
    groups = optimizer_groups(model, config)
    fast = fast_train(config) and not gliner
    fused = fast and next(model.parameters()).device.type == "cuda"
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01, fused=True if fused else None)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min((step + 1) / max(1, config["max_steps"] // 10),
                                    max(0.0, 1 - step / config["max_steps"])),
    )
    rng = random.Random(config.get("data_order_seed", config["seed"]))
    train = list(data["train"])
    if not train:
        raise ValueError("training has no prepared examples")
    objective = config.get("training_objective", "fixed_steps")
    epoch_steps = math.ceil(math.ceil(len(train) / config["batch_size"]) / config["gradient_accumulation"])
    if objective == "epochs" and config["max_steps"] != epoch_steps * config["epochs"]:
        raise ValueError("epoch objective max_steps disagrees with actual prepared rows/windows")
    precision = config.get("precision", "fp32")
    loss_options = {"gliner": gliner, "causal": causal, "precision": precision,
                    "batch_size": eval_batch_size(config)}
    initial = evaluate_loss(model, data["dev"], collate, **loss_options)
    log_event(output, step=0, dev_loss=initial)
    final_loss, checkpoint = initial, None
    batches, cursor = [], 0
    seen, units, documents, input_tokens, supervised_tokens, target_elements = set(), 0, 0.0, 0, 0, 0
    pool_ids = {row.get("document_id", row.get("id", str(i))) for i, row in enumerate(train)}
    fallback_ids = {id(row): str(i) for i, row in enumerate(train)}
    started = time.perf_counter()
    if next(model.parameters()).device.type == "cuda":
        torch.cuda.synchronize()
    for step in range(1, config["max_steps"] + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        detached_losses = []
        if cursor >= len(batches):
            rng.shuffle(train)
            batches = [train[i:i + config["batch_size"]] for i in range(0, len(train), config["batch_size"])]
            cursor = 0
        microbatches = batches[cursor:cursor + config["gradient_accumulation"]]
        cursor += len(microbatches)
        for examples in microbatches:
            batch = collate(examples)
            with autocast_context(model, precision):
                loss = model(**batch).loss
            if gliner:
                loss = loss / len(examples)
            if fast:
                detached_losses.append(loss.detach())
            else:
                if not torch.isfinite(loss):
                    raise RuntimeError("nonfinite train loss")
                total_loss += float(loss.detach()) / len(microbatches)
            (loss / len(microbatches)).backward()
            units += len(examples)
            for row in examples:
                seen.add(row.get("document_id", row.get("id", fallback_ids[id(row)])))
                documents += 1 / row.get("window_count", 1)
            if fast:
                # The two padded_batch collators add only masked padding.
                input_tokens += sum(sum(row["attention_mask"]) for row in examples)
                supervised_tokens += sum(supervised_count(row, causal) for row in examples)
                continue
            if "attention_mask" in batch:
                input_tokens += int(batch["attention_mask"].sum())
            if "labels" in batch:
                target = batch["labels"]
                if gliner:
                    target_elements += target.numel()
                else:
                    supervised_tokens += int((target[:, 1:] if causal else target).ne(-100).sum())
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=not fast)
        if fast:
            # One host synchronization per update, before any parameter mutation.
            grad_norm, *values = torch.stack([norm, *detached_losses]).tolist()
            if not all(map(math.isfinite, values)):
                raise RuntimeError("nonfinite train loss")
            if not math.isfinite(grad_norm):
                raise RuntimeError("nonfinite gradient norm")
            total_loss = sum(value / len(microbatches) for value in values)
        else:
            grad_norm = float(norm)
        if grad_norm <= 0:
            raise RuntimeError("no nonzero training gradient")
        optimizer.step()
        scheduler.step()
        log_event(output, step=step, train_loss=total_loss, gradient_norm=grad_norm,
                  learning_rate=scheduler.get_last_lr()[0], examples_processed=units,
                  unique_documents_seen=len(seen), effective_epochs=documents / len(pool_ids),
                  input_tokens=input_tokens, supervised_tokens=None if gliner else supervised_tokens)
        if step % config["eval_steps"] == 0 or step == config["max_steps"]:
            final_loss = evaluate_loss(model, data["dev"], collate, **loss_options)
            log_event(output, step=step, dev_loss=final_loss)
        if step % config["save_steps"] == 0 or step == config["max_steps"]:
            checkpoint = output / f"checkpoint-{step}"
            checkpoint.mkdir(exist_ok=False)
            save_checkpoint(model, checkpoint)
            torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                        "steps": step, "python_rng": rng.getstate(),
                        "torch_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available()
                        else None}, checkpoint / "optimizer-state.pt")
            write_json(checkpoint / "checkpoint-manifest.json", {
                "step": step, "dev_loss_latest": final_loss,
                "files": {str(p.relative_to(checkpoint)): sha256(p)
                          for p in sorted(checkpoint.rglob("*")) if p.is_file()},
            })
    cuda = next(model.parameters()).device.type == "cuda"
    if cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    return {"steps": config["max_steps"], "initial_dev_loss": initial,
            "final_dev_loss": final_loss, "checkpoint": str(checkpoint),
            "training_objective": objective, "prepared_examples": len(train),
            "fast_train": fast, "fused_adamw": fused, "eval_batch_size": loss_options["batch_size"],
            "source_documents": len(pool_ids), "examples_processed": units,
            "document_equivalents_processed": documents, "unique_documents_seen": len(seen),
            "effective_epochs": documents / len(pool_ids), "prepared_unit_epochs": units / len(train),
            "input_tokens": input_tokens, "supervised_tokens": None if gliner else supervised_tokens,
            "span_target_elements": target_elements if gliner else None,
            "seen_document_ids_sha256": hashlib.sha256(json.dumps(sorted(seen)).encode()).hexdigest(),
            "train_eval_save_wall_seconds": elapsed, "gpu_wall_seconds": elapsed if cuda else None,
            "gpu_seconds_scope": "single_device_training_validation_and_checkpoint_wall_time" if cuda else None,
            "optimizer_groups": [{"name": group["group_name"],
                                  "initial_learning_rate": group["initial_lr"],
                                  "parameters": sum(p.numel() for p in group["params"])}
                                 for group in optimizer.param_groups]}


def prepare_frozen_qwen_base(model, *, training):
    """One precision policy for training, reload and both inference variants."""
    from peft import prepare_model_for_kbit_training

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=training)
    model.config.use_cache = not training
    if not training:
        model.gradient_checkpointing_disable()
        if hasattr(model, "_require_grads_hook"):
            model.disable_input_require_grads()
        model.eval()
    return model


def worker(receipt_path):
    import torch

    worker_started = time.perf_counter()
    receipt = json.loads(Path(receipt_path).read_text())
    config, model_info = load_config(receipt["config_path"])
    if (config != receipt["config"] or sha256(receipt["config_path"]) != receipt["config_sha256"]
            or source_receipt()["sha256"] != receipt["source"]["sha256"]):
        raise ValueError("source or config changed after launch")
    check_cuda(config)
    check_environment()
    rows, audit = audit_corpus(receipt["corpus_root"], config["method"], config["train_rows"], config=config)
    if audit != receipt["corpus"]:
        raise ValueError("corpus changed after launch")
    review = review_gate(config, audit, rows, receipt.get("review", {}).get("receipt_path"))
    if review != receipt["review"]:
        raise ValueError("human review declaration changed after launch")
    torch.manual_seed(config["seed"])
    torch.cuda.manual_seed_all(config["seed"])
    random.seed(config["seed"])
    import numpy as np

    np.random.seed(config["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    output = Path(receipt["output"])
    if config["method"] == "qwen_sft":
        from huggingface_hub import snapshot_download
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        snapshot = snapshot_download(model_info["repo_id"], revision=model_info["revision"],
                                     allow_patterns=["*.json", "*.safetensors", "*.txt",
                                                     "*.model", "*.jinja"])
        write_json(output / "model-inputs.json", {
            "repo_id": model_info["repo_id"], "revision": model_info["revision"],
            "files": {str(p.relative_to(snapshot)): sha256(p)
                      for p in sorted(Path(snapshot).rglob("*")) if p.is_file()},
        })
        tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True,
                                                  trust_remote_code=False)
        tokenizer.pad_token = tokenizer.eos_token
        data = prepare_qwen(rows, config, tokenizer, output)
        quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                         bnb_4bit_use_double_quant=True,
                                         bnb_4bit_compute_dtype=torch.bfloat16)

        def base_model():
            result = AutoModelForCausalLM.from_pretrained(
                snapshot, local_files_only=True, trust_remote_code=False,
                quantization_config=quantization, device_map={"": 0}, torch_dtype=torch.bfloat16,
                attn_implementation=config.get("attention_implementation", "eager"),
            )
            result.config.use_cache = False
            return result

        model = prepare_frozen_qwen_base(base_model(), training=True)
        model = get_peft_model(model, LoraConfig(
            r=config["lora_r"], lora_alpha=config["lora_alpha"],
            lora_dropout=config["lora_dropout"], target_modules="all-linear", bias="none",
            task_type="CAUSAL_LM",
        ))

        def collate(examples):
            return padded_batch(examples, tokenizer.pad_token_id, "cuda:0")

        def save(model, destination):
            model.save_pretrained(destination, safe_serialization=True)
            tokenizer.save_pretrained(destination)

        result = fit(model, data, config, output, collate, save)
        del model
        torch.cuda.empty_cache()
        reloaded = PeftModel.from_pretrained(prepare_frozen_qwen_base(base_model(), training=False),
                                             result["checkpoint"], is_trainable=False)
        result["reload_dev_loss"] = evaluate_loss(reloaded, data["dev"], collate, batch_size=eval_batch_size(config),
                                                  precision=config.get("precision", "fp32"))
    elif config["method"] == "mmbert":
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        from .encoder import label_maps

        snapshot = snapshot_download(model_info["repo_id"], revision=model_info["revision"],
                                     allow_patterns=model_info["download_allow_patterns"])
        write_json(output / "model-inputs.json", {
            "repo_id": model_info["repo_id"], "revision": model_info["revision"],
            "tokenizer_revision": model_info["revision"],
            "files": {str(p.relative_to(snapshot)): sha256(p)
                      for p in sorted(Path(snapshot).rglob("*")) if p.is_file()},
        })
        tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True,
                                                  use_fast=True, trust_remote_code=False)
        data = prepare_encoder(rows, config, tokenizer, output)
        id2label, label2id = label_maps()
        model = AutoModelForTokenClassification.from_pretrained(
            snapshot, local_files_only=True, trust_remote_code=False, weights_only=True,
            num_labels=len(id2label), id2label=id2label, label2id=label2id,
            attn_implementation=config["attention_implementation"], reference_compile=False,
            torch_dtype=torch.float32,
        ).to("cuda:0")

        def collate(examples):
            return padded_batch(examples, tokenizer.pad_token_id, "cuda:0")

        def save(model, destination):
            model.save_pretrained(destination, safe_serialization=True)
            tokenizer.save_pretrained(destination)
            write_json(destination / "label-map.json", id2label)

        result = fit(model, data, config, output, collate, save, causal=False)
        del model
        torch.cuda.empty_cache()
        reloaded = AutoModelForTokenClassification.from_pretrained(
            result["checkpoint"], local_files_only=True, trust_remote_code=False,
            weights_only=True, attn_implementation=config["attention_implementation"],
            reference_compile=False, torch_dtype=torch.float32,
        ).to("cuda:0")
        result["reload_dev_loss"] = evaluate_loss(reloaded, data["dev"], collate, causal=False,
                                                  batch_size=eval_batch_size(config),
                                                  precision=config["precision"])
    else:
        from gliner import GLiNER
        from gliner.data_processing.collator import DataCollator

        from .train import move_batch

        base = receipt.get("base_model")
        if not base:
            raise ValueError("GLiNER requires --base-model PATH to verified local assets")
        manifest = verify_model(base)
        if manifest["revision"] != model_info["revision"] or manifest.get(
            "encoder_revision"
        ) != model_info["encoder_revision"]:
            raise ValueError("GLiNER model/encoder revision mismatch")
        if sha256(Path(base) / "manifest.json") != receipt["base_model_manifest_sha256"]:
            raise ValueError("GLiNER base changed after launch")
        write_json(output / "model-inputs.json", manifest)
        model = GLiNER.from_pretrained(base, local_files_only=True, strict=True)
        data = prepare_gliner(rows, config, model, output)
        model.to("cuda:0")
        processor = DataCollator(model.config, data_processor=model.data_processor,
                                 prepare_labels=True)

        def collate(examples):
            return move_batch(processor(examples), "cuda:0")

        def save(model, destination):
            model.save_pretrained(destination, safe_serialization=True)
            write_json(destination / "label-map.json", {v: k for k, v in TRAIN_LABELS.items()})

        result = fit(model, data, config, output, collate, save, gliner=True)
        del model
        torch.cuda.empty_cache()
        reloaded = GLiNER.from_pretrained(result["checkpoint"], local_files_only=True, strict=True)
        reloaded.to("cuda:0")
        result["reload_dev_loss"] = evaluate_loss(reloaded, data["dev"], collate, gliner=True,
                                                  precision=config.get("precision", "fp32"))
    result["reload_loss_delta"] = abs(result["reload_dev_loss"] - result["final_dev_loss"])
    result["reload_tolerance"] = 0.02
    if result["reload_loss_delta"] > result["reload_tolerance"]:
        raise RuntimeError("save/reload dev loss mismatch")
    result["peak_cuda_bytes"] = torch.cuda.max_memory_allocated()
    result["recipe"] = runtime_recipe(config)
    result["recipe"]["scientific_selection_authorized"] = review["authorized"] and review["required"]
    result["parameter_dtypes"] = dict(Counter(str(p.dtype) for p in reloaded.parameters()))
    result["parameter_count"] = sum(p.numel() for p in reloaded.parameters())
    result["effective_attention_implementation"] = getattr(reloaded.config, "_attn_implementation", "eager")
    torch.cuda.synchronize()
    result["worker_wall_seconds"] = time.perf_counter() - worker_started
    result["billable_wall_seconds"] = None
    result["scientific_quality_claim"] = False
    write_json(output / "result.json", result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--config")
    parser.add_argument("--corpus-root")
    parser.add_argument("--output")
    parser.add_argument("--base-model")
    parser.add_argument("--hourly-rate-usd", type=float)
    parser.add_argument("--review-receipt")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if args.worker:
        worker(args.worker)
        return
    if not all((args.config, args.corpus_root, args.output)) or not any(
        (args.dry_run, args.preflight, args.execute)
    ):
        parser.error("--config, --corpus-root, --output and one explicit mode are required")
    output = Path(args.output).resolve()
    corpus = Path(args.corpus_root).resolve()
    if output.is_relative_to(corpus):
        raise ValueError("output must be outside the immutable corpus")
    output.mkdir(parents=True, exist_ok=False)
    receipt = {"schema_version": 1, "status": "running", "started_unix": time.time(),
               "mode": "dry-run" if args.dry_run else "preflight" if args.preflight else "execute",
               "output": str(output), "corpus_root": str(corpus),
               "config_path": str(Path(args.config).resolve()),
               "optimizer_steps": 0, "training_executed": False,
               "data_selection_seed": DATA_SELECTION_SEED,
               "python": sys.version, "platform": platform.platform()}
    receipt_path = output / "receipt.json"
    try:
        config, model_info = load_config(args.config)
        receipt.update(config=config, model=model_info, config_sha256=sha256(args.config),
                       source=source_receipt(), recipe=runtime_recipe(config))
        if config["method"] == "qwen_sft":
            receipt["qwen_base_precision_policy"] = QWEN_BASE_PRECISION_POLICY
        rows, audit = audit_corpus(corpus, config["method"], config["train_rows"], config=config)
        receipt["corpus"] = audit
        receipt["review"] = review_gate(config, audit, rows, args.review_receipt)
        receipt["recipe"]["scientific_selection_authorized"] = (
            receipt["review"]["authorized"] and receipt["review"]["required"]
        )
        if args.hourly_rate_usd is not None:
            receipt["budget"] = estimated_budget(config, args.hourly_rate_usd)
        elif not args.dry_run:
            raise ValueError("--hourly-rate-usd is required for preflight/execute")
        if not args.dry_run:
            receipt["gpu"] = check_cuda(config)
            receipt["environment"] = check_environment()
            if config["method"] == "gliner":
                if not args.base_model:
                    raise ValueError("GLiNER requires --base-model")
                base = Path(args.base_model).resolve()
                manifest = verify_model(base)
                if manifest.get("revision") != model_info["revision"] or manifest.get(
                    "encoder_revision"
                ) != model_info["encoder_revision"]:
                    raise ValueError("GLiNER base model revision mismatch")
                receipt.update(base_model=str(base),
                               base_model_manifest_sha256=sha256(base / "manifest.json"))
            if args.preflight and config["method"] in {"qwen_sft", "mmbert"}:
                from transformers import AutoTokenizer

                tokenizer = AutoTokenizer.from_pretrained(
                    model_info["repo_id"], revision=model_info["revision"], trust_remote_code=False,
                )
                prepare = prepare_qwen if config["method"] == "qwen_sft" else prepare_encoder
                prepare(rows, config, tokenizer, output)
        write_json(receipt_path, receipt)
        if args.execute:
            env = dict(os.environ, PYTHONPATH=str(ROOT / "src"),
                       HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false",
                       CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONHASHSEED=str(config["seed"]))
            with gpu_job_lock():
                run_watchdog([sys.executable, "-m", "privacy_gateway.research.training_runtime",
                              "--worker", str(receipt_path)], output,
                             config["max_wall_seconds"], env)
            result = json.loads((output / "result.json").read_text())
            receipt.update(training_executed=True, optimizer_steps=result["steps"], result=result)
        receipt["status"] = "complete"
    except BaseException as exc:
        receipt.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        receipt["finished_unix"] = time.time()
        receipt["parent_wall_seconds"] = receipt["finished_unix"] - receipt["started_unix"]
        metrics = output / "metrics.jsonl"
        if metrics.exists():
            completed = []
            for line in metrics.read_text().splitlines():
                try:
                    event = json.loads(line)
                    if "train_loss" in event:
                        completed.append(event["step"])
                        receipt["latest_training_accounting"] = {key: event[key] for key in (
                            "examples_processed", "unique_documents_seen", "effective_epochs",
                            "input_tokens", "supervised_tokens") if key in event}
                except (ValueError, KeyError):
                    pass
            receipt["optimizer_steps"] = max(completed, default=0)
            receipt["training_executed"] = bool(completed)
        write_json(receipt_path, receipt)
        write_json(output / "run.json", receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
