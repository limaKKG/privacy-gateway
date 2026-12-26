import argparse
import json
import math
import os
import random
import subprocess
import time
from collections import Counter
from pathlib import Path

from ..assets import sha256, verify_model
from .data import audit, read_rows, write_rows
from .sources import TRAIN_LABELS


def load_config(path):
    config = json.loads(Path(path).read_text())
    allowed = {
        "base_model",
        "data_root",
        "output",
        "seed",
        "device",
        "epochs",
        "batch_size",
        "gradient_accumulation",
        "encoder_lr",
        "head_lr",
        "weight_decay",
        "warmup_fraction",
        "max_grad_norm",
        "max_words",
        "overlap_words",
        "precision",
        "max_steps",
        "max_train_rows",
        "max_dev_rows",
    }
    if set(config) != allowed:
        raise ValueError("Training configuration fields do not match the schema")
    for key in ("epochs", "batch_size", "gradient_accumulation", "max_words", "max_dev_rows"):
        if not isinstance(config[key], int) or config[key] < 1:
            raise ValueError("Training limits must be positive integers")
    if not 0 < config["overlap_words"] < config["max_words"] or config["max_words"] > 384:
        raise ValueError("Invalid training windows")
    if config["precision"] not in {"fp32", "bf16"}:
        raise ValueError("Unsupported training precision")
    if not 0 <= config["warmup_fraction"] < 1:
        raise ValueError("Invalid warmup fraction")
    return config


def convert(row, splitter, max_width, max_words, overlap):
    tokens = list(splitter(row["text"]))
    starts = {item[1]: i for i, item in enumerate(tokens)}
    ends = {item[2]: i for i, item in enumerate(tokens)}
    entities = []
    for span in row["spans"]:
        if span["start"] not in starts or span["end"] not in ends:
            raise ValueError("subword_annotation_boundary")
        start, end = starts[span["start"]], ends[span["end"]]
        if end - start + 1 > max_width:
            raise ValueError("entity_exceeds_model_span_width")
        entities.append([start, end, TRAIN_LABELS[span["label"]]])
    result, covered = [], set()
    for start in range(0, len(tokens), max_words - overlap):
        end = min(start + max_words, len(tokens))
        if any(a < end and b >= start and not start <= a <= b < end for a, b, _ in entities):
            continue
        labels = []
        for index, (a, b, label) in enumerate(entities):
            if start <= a <= b < end:
                covered.add(index)
                labels.append([a - start, b - start, label])
        result.append(
            {
                "id": row["id"] + f":{start}",
                "group_id": row["group_id"],
                "tokenized_text": [x[0] for x in tokens[start:end]],
                "ner": labels,
                "negatives": list(TRAIN_LABELS.values()),
                "label": list(TRAIN_LABELS.values()),
            }
        )
        if end == len(tokens):
            break
    if len(covered) != len(entities) or not result:
        raise ValueError("entity_not_covered_by_windows")
    return result


def prepare_training(config, model):
    root = Path(config["data_root"])
    checked = audit(root)
    stats = {
        "source_audit": checked,
        "max_width": model.config.max_width,
        "max_words": config["max_words"],
        "overlap_words": config["overlap_words"],
        "splits": {},
    }
    data = {}
    for split in ("train", "dev"):
        rows = list(read_rows(root / "prepared" / (split + ".jsonl.gz")))
        random.Random(config["seed"]).shuffle(rows)
        limit = config["max_train_rows"] if split == "train" else config["max_dev_rows"]
        if limit:
            rows = rows[:limit]
        converted, rejected = [], Counter()
        for row in rows:
            try:
                converted.extend(
                    convert(
                        row,
                        model.data_processor.words_splitter,
                        model.config.max_width,
                        config["max_words"],
                        config["overlap_words"],
                    )
                )
            except ValueError as exc:
                rejected[str(exc)] += 1
        path = root / "gliner" / (split + ".jsonl.gz")
        write_rows(path, converted)
        stats["splits"][split] = {
            "source_rows": len(rows),
            "windows": len(converted),
            "negative_windows": sum(not r["ner"] for r in converted),
            "rejected_documents": dict(rejected),
            "sha256": sha256(path),
        }
        data[split] = converted
    (root / "gliner/manifest.json").write_text(json.dumps(stats, indent=2) + "\n")
    return data, stats


def move_batch(batch, device):
    return {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train-gliner.json")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
    )
    import torch
    from gliner import GLiNER
    from gliner.data_processing.collator import DataCollator

    torch.set_num_threads(4)
    random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    verify_model(config["base_model"])
    model = GLiNER.from_pretrained(config["base_model"], local_files_only=True, strict=True)
    data, stats = prepare_training(config, model)
    if args.prepare_only:
        print(json.dumps(stats, indent=2))
        return
    collator = DataCollator(
        model.config,
        data_processor=model.data_processor,
        prepare_labels=True,
    )
    if args.preflight:
        positive = next(row for row in data["train"] if row["ner"])
        negative = next(row for row in data["train"] if not row["ner"])
        with torch.inference_mode():
            result = model.eval()(**collator([positive, negative]))
        if not torch.isfinite(result.loss):
            raise ValueError("Non-finite preflight loss")
        print(
            json.dumps(
                {
                    "mode": "preflight",
                    "optimizer_steps": 0,
                    "backward_calls": 0,
                    "finite_loss": float(result.loss),
                    "positive_and_negative_batch": True,
                    "data": stats,
                },
                indent=2,
            )
        )
        return
    if config["device"] == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by this config; no training started")
    if config["precision"] == "bf16" and (
        config["device"] != "cuda" or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("BF16 requires a compatible CUDA device")
    output = Path(config["output"])
    output.mkdir(parents=True, exist_ok=False)
    model.to(config["device"])
    encoder, head = [], []
    for name, parameter in model.named_parameters():
        (encoder if "token_rep_layer" in name else head).append(parameter)
    optimizer = torch.optim.AdamW(
        [
            {"params": encoder, "lr": config["encoder_lr"]},
            {"params": head, "lr": config["head_lr"]},
        ],
        weight_decay=config["weight_decay"],
    )
    batches = math.ceil(len(data["train"]) / config["batch_size"])
    total_steps = config["epochs"] * math.ceil(batches / config["gradient_accumulation"])
    if config["max_steps"]:
        total_steps = min(total_steps, config["max_steps"])
    warmup = max(1, int(total_steps * config["warmup_fraction"]))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: min(
            (step + 1) / warmup, max(0.0, (total_steps - step) / max(1, total_steps - warmup))
        ),
    )
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True)
    metadata = {
        "config": config,
        "commit": git.stdout.strip() or None,
        "dirty": bool(status.stdout.strip()),
        "data": stats,
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name() if config["device"] == "cuda" else config["device"],
        "model_manifest_sha256": sha256(Path(config["base_model"]) / "manifest.json"),
        "started_unix": time.time(),
        "status": "running",
    }
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    steps, best = 0, float("inf")
    try:
        for epoch in range(config["epochs"]):
            model.train()
            random.Random(config["seed"] + epoch).shuffle(data["train"])
            optimizer.zero_grad(set_to_none=True)
            for batch_index, offset in enumerate(
                range(0, len(data["train"]), config["batch_size"])
            ):
                examples = data["train"][offset : offset + config["batch_size"]]
                batch = move_batch(collator(examples), config["device"])
                group_size = min(
                    config["gradient_accumulation"],
                    batches
                    - (batch_index // config["gradient_accumulation"])
                    * config["gradient_accumulation"],
                )
                with torch.autocast(
                    device_type="cuda", dtype=torch.bfloat16, enabled=config["precision"] == "bf16"
                ):
                    loss = model(**batch).loss / len(examples) / group_size
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite loss; experiment aborted")
                loss.backward()
                if (batch_index + 1) % config[
                    "gradient_accumulation"
                ] == 0 or batch_index + 1 == batches:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), config["max_grad_norm"], error_if_nonfinite=True
                    )
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    steps += 1
                    print(
                        json.dumps(
                            {
                                "epoch": epoch + 1,
                                "step": steps,
                                "scaled_microbatch_loss": float(loss.detach()),
                            }
                        ),
                        flush=True,
                    )
                if steps >= total_steps:
                    break
            model.eval()
            losses = []
            with torch.inference_mode():
                for offset in range(0, len(data["dev"]), config["batch_size"]):
                    examples = data["dev"][offset : offset + config["batch_size"]]
                    with torch.autocast(
                        device_type="cuda",
                        dtype=torch.bfloat16,
                        enabled=config["precision"] == "bf16",
                    ):
                        loss = model(**move_batch(collator(examples), config["device"])).loss
                    if not torch.isfinite(loss):
                        raise RuntimeError("Non-finite validation loss")
                    losses.append((float(loss), len(examples)))
            dev_loss = sum(value for value, _ in losses) / sum(count for _, count in losses)
            checkpoint = output / f"epoch-{epoch + 1}"
            model.save_pretrained(checkpoint, safe_serialization=True)
            (checkpoint / "label-map.json").write_text(
                json.dumps({v: k for k, v in TRAIN_LABELS.items()}, indent=2) + "\n"
            )
            checkpoint_manifest = {
                "base_manifest": metadata["model_manifest_sha256"],
                "trained_here": True,
                "epoch": epoch + 1,
                "steps": steps,
                "dev_loss": dev_loss,
                "files": {p.name: sha256(p) for p in checkpoint.iterdir() if p.is_file()},
            }
            (checkpoint / "manifest.json").write_text(
                json.dumps(checkpoint_manifest, indent=2) + "\n"
            )
            torch.save(
                {
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "steps": steps,
                    "rng": torch.get_rng_state(),
                },
                output / "optimizer-state.pt",
            )
            if dev_loss < best:
                best = dev_loss
                (output / "candidate.json").write_text(
                    json.dumps(
                        {
                            "path": str(checkpoint),
                            "selection": "dev_loss_provisional; run span and leakage evaluation before promotion",
                            "dev_loss": best,
                        },
                        indent=2,
                    )
                    + "\n"
                )
            if steps >= total_steps:
                break
        metadata.update(status="complete", steps=steps, finished_unix=time.time())
    except BaseException:
        metadata.update(status="failed", steps=steps, finished_unix=time.time())
        raise
    finally:
        if config["device"] == "cuda":
            metadata["peak_cuda_bytes"] = torch.cuda.max_memory_allocated()
        (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
