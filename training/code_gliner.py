import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from privacy_gateway.assets import ENCODER_REVISION, MODEL_REVISION, sha256, verify_model
from privacy_gateway.research.metrics import read_jsonl
from privacy_gateway.research.rewards import validate_spans
from privacy_gateway.research.sources import TRAIN_LABELS
from privacy_gateway.research.train import convert, move_batch
from privacy_gateway.research.training_runtime import optimizer_groups, write_json

ROOT = Path(__file__).resolve().parents[1]
LABELS = list(TRAIN_LABELS.values())
CANONICAL = {v: k for k, v in TRAIN_LABELS.items()}
LEX = re.compile(r"""(?:[a-zA-Z]:)?[/\\]+[^\s'"`<>()\[\]{}:;,|=]+(?<![.!?])|\w+(?:[-_]\w+)*|\S""")
CONFIG = dict(
    schema_version=2,
    method="gliner",
    encoder_learning_rate=2e-5,
    head_learning_rate=1e-4,
    weight_decay=0.01,
    gradient_clip=1.0,
    epochs=1,
    batch_size=8,
    order_seed=42,
    threshold=0.5,
    flat_ner=True,
    multi_label=False,
    labels=TRAIN_LABELS,
    lexer=LEX.pattern,
    scheduler="10% warmup and linear decay",
    optimizer="fused AdamW",
    objective="float32 BCE with logits summed over valid spans and classes, averaged over documents",
)


def lexical_split(text):
    for match in LEX.finditer(text):
        yield match.group(), match.start(), match.end()


def check_lengths(model, words):
    processor = model.data_processor
    tokenizer = processor.transformer_tokenizer
    limit = min(512, tokenizer.model_max_length)
    lengths = []
    for i in range(0, len(words), 128):
        part = words[i : i + 128]
        if any(not t or len(t) > model.config.max_len for t in part):
            raise ValueError("GLiNER word count outside limits")
        inputs, _ = processor.prepare_inputs(part, [LABELS] * len(part))
        if processor.preprocess_text:
            inputs = processor.prepare_texts(inputs)
        ids = tokenizer(inputs, is_split_into_words=True, truncation=False)["input_ids"]
        if any(
            len(x) > limit or x.count(model.config.class_token_index) != len(LABELS) for x in ids
        ):
            raise ValueError("GLiNER subword or class count outside limits")
        lengths.extend(map(len, ids))
    return lengths


def prepare(model, rows):
    data = []
    for row in rows:
        try:
            spans = validate_spans(row["text"], row["spans"])
            converted = convert(row, lexical_split, model.config.max_width, model.config.max_len, 0)
            if len(converted) != 1 or len(converted[0]["ner"]) != len(spans):
                raise ValueError("incomplete document")
        except ValueError as exc:
            raise ValueError(f"{row['id']} training alignment failure: {exc}") from exc
        data.append(dict(converted[0], document_id=row["id"]))
    lengths = check_lengths(model, [d["tokenized_text"] for d in data])
    for d, n in zip(data, lengths, strict=True):
        d["size"] = n
    return data


def chunks(data, batch_size):
    order = list(data)
    rng = random.Random(CONFIG["order_seed"])
    rng.shuffle(order)
    order.sort(key=lambda x: x["size"])
    batches = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    rng.shuffle(batches)
    return batches


def collate(model, rows):
    import torch
    from gliner.data_processing.collator import DataCollator

    loader = DataCollator(model.config, data_processor=model.data_processor, entity_types=LABELS)
    batch = loader(rows)
    width = model.config.max_width
    labels = torch.zeros((*batch["span_mask"].shape, len(LABELS)), dtype=torch.float32)
    for i, row in enumerate(rows):
        if int(batch["attention_mask"][i].sum()) != row["size"] or int(
            batch["words_mask"][i].max()
        ) != len(row["tokenized_text"]):
            raise ValueError("GLiNER prompt or word count changed")
        for a, b, name in row["ner"]:
            j = a * width + b - a
            if batch["span_idx"][i, j].tolist() != [a, b] or not batch["span_mask"][i, j]:
                raise ValueError("span alignment failure")
            labels[i, j, LABELS.index(name)] = 1
    batch["labels"] = labels
    return batch


def predict(model, rows, path):
    import torch

    model.eval()
    texts = [r["text"] for r in rows]
    lengths = check_lengths(model, [[x[0] for x in lexical_split(t)] for t in texts])
    order = sorted(range(len(rows)), key=lambda i: lengths[i])
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        answers = model.run(
            [texts[i] for i in order],
            LABELS,
            batch_size=CONFIG["batch_size"],
            flat_ner=CONFIG["flat_ner"],
            multi_label=CONFIG["multi_label"],
            threshold=CONFIG["threshold"],
        )
    torch.cuda.synchronize()
    duration = time.perf_counter() - start
    predictions = {}
    for i, spans in zip(order, answers, strict=True):
        values = [dict(start=s["start"], end=s["end"], label=CANONICAL[s["label"]]) for s in spans]
        validate_spans(texts[i], values)
        predictions[i] = dict(id=rows[i]["id"], spans=values, parse_error=None)
    with path.open("x") as f:
        for i in range(len(rows)):
            print(json.dumps(predictions[i], ensure_ascii=False), file=f)
    return dict(
        rows=len(rows),
        seconds=duration,
        docs_per_second=len(rows) / duration,
        subwords=sum(lengths),
        max_subwords=max(lengths),
        sha256=sha256(path),
    )


def valid_span_loss(logits, targets, valid):
    import torch

    scores = logits.float().flatten(1, 2)
    if scores.shape != targets.shape or valid.shape != scores.shape[:2]:
        raise ValueError("unexpected span tensor shape")
    loss = torch.nn.functional.binary_cross_entropy_with_logits(scores, targets, reduction="none")
    return (loss * valid.unsqueeze(-1)).sum() / len(logits)


def objective_check(model):
    import torch

    values = {}
    for target in (0, 1):
        for name in ("library", "study"):
            scores = torch.tensor([[[[3.0]]]], requires_grad=True)
            labels = torch.full((1, 1, 1), float(target))
            valid = torch.ones(1, 1)
            if name == "library":
                loss = model.model.loss(scores, labels, valid, valid)
            else:
                loss = valid_span_loss(scores, labels, valid)
            gradient = float(torch.autograd.grad(loss, scores)[0].item())
            values[f"{name}_target_{target}"] = gradient
    if not values["study_target_0"] > 0 > values["study_target_1"]:
        raise RuntimeError("unresponsive training objective")
    return dict(logit=3.0, gradients=values)


def fit(model, data, output):
    import torch
    from gliner.data_processing.collator import DataCollator

    batches = chunks(data, CONFIG["batch_size"])
    check = DataCollator(model.config, data_processor=model.data_processor, prepare_labels=True)
    reference = check(batches[0])
    optimized = collate(model, batches[0])
    if set(reference) != set(optimized) or any(
        not torch.equal(v, optimized[k]) for k, v in reference.items()
    ):
        raise RuntimeError("collation differs from GLiNER reference")
    opt = torch.optim.AdamW(
        optimizer_groups(model, CONFIG), weight_decay=CONFIG["weight_decay"], fused=True
    )
    steps = len(batches)
    warm = max(1, steps // 10)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min((i + 1) / warm, (steps - i) / max(1, steps - warm + 1))
    )
    model.train()
    seen = []
    tokens = padded = 0
    torch.cuda.synchronize()
    start = time.perf_counter()
    with (output / "metrics.jsonl").open("x") as stream:
        for step, examples in enumerate(batches, 1):
            batch = collate(model, examples)
            tokens += int(batch["attention_mask"].sum())
            padded += batch["input_ids"].numel()
            batch = move_batch(batch, "cuda")
            opt.zero_grad(set_to_none=True)
            targets = batch.pop("labels")
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                scores = model(**batch).logits
            loss = valid_span_loss(scores, targets, batch["span_mask"])
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG["gradient_clip"])
            value, grad = torch.stack([loss.detach().float(), norm.float()]).tolist()
            if not math.isfinite(value) or not math.isfinite(grad) or grad <= 0:
                raise RuntimeError(f"invalid loss or gradient at step {step}")
            rates = scheduler.get_last_lr()
            opt.step()
            scheduler.step()
            seen.extend(d["document_id"] for d in examples)
            event = dict(
                step=step,
                loss=value,
                grad_norm=grad,
                learning_rates=rates,
                input_tokens=tokens,
                documents=len(seen),
                elapsed=time.perf_counter() - start,
            )
            print(json.dumps(event, allow_nan=False), file=stream, flush=True)
            if step % 25 == 0 or step == steps:
                print(json.dumps(event), flush=True)
    torch.cuda.synchronize()
    duration = time.perf_counter() - start
    if len(set(seen)) != len(data):
        raise RuntimeError("incomplete training exposure")
    write_json(output / "seen.json", seen)
    return dict(
        steps=steps,
        unique_documents_seen=len(set(seen)),
        seen_document_ids_sha256=hashlib.sha256(json.dumps(sorted(seen)).encode()).hexdigest(),
        order_sha256=sha256(output / "seen.json"),
        input_tokens=tokens,
        padded_tokens=padded,
        seconds=duration,
        docs_per_second=len(data) / duration,
        tokens_per_second=tokens / duration,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
    )


def probe(model, data):
    import torch

    model.eval()
    with torch.inference_mode():
        batch = collate(model, data[:2])
        batch.pop("labels")
        scores = model(**move_batch(batch, "cuda")).logits.float().cpu()
    if not torch.isfinite(scores).all():
        raise ValueError("invalid probe logits")
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=Path, default=ROOT / "models/gliner-pii")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    output = args.output
    output.mkdir(exist_ok=False, parents=True)
    path = output / "receipt.json"
    rec = dict(
        status="running",
        seed=args.seed,
        started_unix=time.time(),
        config=CONFIG,
        limitation="PII pretraining does not specify the local disclosure policy. Both arms use identical lexical segmentation and label prompts.",
        selection="Fixed one epoch, no development-based tuning",
        model_training_executed=False,
    )
    write_json(path, rec)
    try:
        os.environ.update(
            HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false"
        )
        import numpy as np
        import torch
        from gliner import GLiNER

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("requires a BF16 GPU")
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
        base = args.base_model.resolve()
        manifest = verify_model(base)
        if (
            manifest["revision"] != MODEL_REVISION
            or manifest["encoder_revision"] != ENCODER_REVISION
        ):
            raise ValueError("unapproved GLiNER revision")
        rec.update(
            base=manifest,
            device=torch.cuda.get_device_name(),
            precision="bf16 training, fp32 inference",
            packages={
                p: importlib.metadata.version(p)
                for p in ("torch", "gliner", "transformers", "numpy")
            },
            data={s: sha256(args.data / f"{s}.jsonl") for s in ("train", "dev")},
            source={
                str(f.relative_to(ROOT)): sha256(f)
                for f in [
                    Path(__file__).resolve(),
                    ROOT / "src/privacy_gateway/assets.py",
                    *(ROOT / "src/privacy_gateway/research").glob("*.py"),
                ]
            },
        )
        train, dev = [read_jsonl(args.data / f"{s}.jsonl") for s in ("train", "dev")]
        if (
            not train
            or not dev
            or any(r["split"] != s for s, rows in [("train", train), ("dev", dev)] for r in rows)
        ):
            raise ValueError("invalid split")
        for key in ("id", "text", "scenario_family", "group_id", "identity_group", "template_id"):
            if {r[key] for r in train} & {r[key] for r in dev}:
                raise ValueError(f"overlapping {key}")
        if len({r["id"] for r in train + dev}) != len(train) + len(dev):
            raise ValueError("duplicate IDs")

        def load(source):
            model = GLiNER.from_pretrained(str(source), local_files_only=True, strict=True)
            model.data_processor.words_splitter = lexical_split
            return model.to("cuda").eval()

        model = load(base)
        rec["objective_check"] = objective_check(model)
        data = prepare(model, train)
        rec["training_labels"] = dict(Counter(s["label"] for row in train for s in row["spans"]))
        rec["frozen"] = predict(model, dev, output / "frozen.jsonl")
        write_json(path, rec)
        torch.cuda.reset_peak_memory_stats()
        rec["training"] = fit(model, data, output)
        rec["model_training_executed"] = True
        rec["optimizer_steps"] = rec["training"]["steps"]
        reference = probe(model, data)
        checkpoint = output / "checkpoint"
        checkpoint.mkdir()
        model.save_pretrained(checkpoint, safe_serialization=True)
        write_json(checkpoint / "label-map.json", CANONICAL)
        write_json(checkpoint / "lexical-policy.json", CONFIG)
        files = {p.name: sha256(p) for p in sorted(checkpoint.iterdir()) if p.is_file()}
        write_json(
            checkpoint / "checkpoint-manifest.json",
            dict(files=files, step=rec["training"]["steps"]),
        )
        rec.update(
            checkpoint=str(checkpoint),
            manifest_sha256=sha256(checkpoint / "checkpoint-manifest.json"),
        )
        write_json(path, rec)
        del model
        torch.cuda.empty_cache()
        reloaded = load(checkpoint)
        delta = float((reference - probe(reloaded, data)).abs().max())
        if delta > 1e-4:
            raise RuntimeError(f"reload logit mismatch {delta}")
        rec["reload_logit_max_abs_delta"] = delta
        rec["tuned"] = predict(reloaded, dev, output / "predictions.jsonl")
        rec.update(status="complete", predictions_sha256=rec["tuned"]["sha256"])
    except Exception as exc:
        if (output / "metrics.jsonl").exists():
            rec["optimizer_steps"] = len((output / "metrics.jsonl").read_text().splitlines())
            rec["model_training_executed"] = rec["optimizer_steps"] > 0
        rec.update(status="failed", error=str(exc))
        raise
    finally:
        rec["finished_unix"] = time.time()
        write_json(path, rec)


if __name__ == "__main__":
    main()
