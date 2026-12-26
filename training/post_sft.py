"""Small independent Qwen preference pilots. Execute from the training bundle root."""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from post_objectives import dpo, grpo
from predict import verify_checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from privacy_gateway.research import training_runtime as rt
from privacy_gateway.research.rewards import privacy_reward

ROOT = Path("data/research-compatible-v2/extraction")
NAME = "qwen-0.6b-grounded-pilot-1k-seed42"
SOURCE = Path("jobs") / NAME


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def score(row, answer):
    return privacy_reward(row["text"], row["gold_spans"], answer, representation="grounded")[
        "reward"
    ]


def pair(row, rng):
    gold = row["messages"][2]["content"]
    items = json.loads(gold)
    if not items:
        return None
    item = rng.choice(items)
    if rng.random() < 0.5:
        items.remove(item)
    else:
        item["label"] = "PERSON" if item["label"] != "PERSON" else "PRIVATE_ORG"
    negative = json.dumps(items, ensure_ascii=False, separators=(",", ":"))
    if score(row, gold) != 1 or not -1 < score(row, negative) < 1:
        return None
    return gold, negative


def inputs():
    config, info = rt.load_config(Path("training/configs/v2") / (NAME + ".json"))
    parent = json.loads((SOURCE / "run.json").read_text())
    checkpoint = SOURCE / "checkpoint-125"
    proof = verify_checkpoint(checkpoint, config, info)
    rows, audit = rt.audit_corpus(
        ROOT.resolve(), config["method"], config["train_rows"], config=config
    )
    if (
        parent["status"] != "complete"
        or parent["optimizer_steps"] != 125
        or parent["config"] != config
        or proof["step"] != 125
        or parent["corpus"]["manifest_sha256"] != audit["manifest_sha256"]
        or abs(parent["result"]["final_dev_loss"] - parent["result"]["reload_dev_loss"]) > 1e-4
    ):
        raise ValueError("SFT provenance or reload check failed")
    pool = rt.select_rows(rows["train"], config, "train")
    for row in pool:
        if row["split"] != "train":
            raise ValueError("non-training row")
        rt.validate_messages(row)
    random.Random(42).shuffle(pool)
    return pool, config, info, audit, proof


def load(info, checkpoint):
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    snapshot = snapshot_download(info["repo_id"], revision=info["revision"], local_files_only=True)
    for name, digest in json.loads((SOURCE / "model-inputs.json").read_text())["files"].items():
        if rt.sha256(Path(snapshot) / name) != digest:
            raise ValueError("base changed")
    tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    def adapter(trainable):
        base = AutoModelForCausalLM.from_pretrained(
            snapshot,
            local_files_only=True,
            device_map={"": 0},
            torch_dtype=torch.bfloat16,
            quantization_config=quant,
            attn_implementation="sdpa",
        )
        model = PeftModel.from_pretrained(
            rt.prepare_frozen_qwen_base(base, training=False), checkpoint, is_trainable=trainable
        )
        return model.eval()  # deterministic dropout, gradients still enabled

    return tok, adapter(True), adapter(False).requires_grad_(False)


def logps(model, prefix, answers, eos):
    lengths = torch.tensor([len(a) for a in answers], device=next(model.parameters()).device)
    n = max(map(len, answers))
    mask = torch.arange(n, device=next(model.parameters()).device)[None, :] < lengths[:, None]
    ids = torch.tensor(
        [prefix + a + [eos] * (n - len(a)) for a in answers], device=next(model.parameters()).device
    )
    if getattr(getattr(model, "config", None), "model_type", None) == "qwen3":
        # Only the final prompt position and completion positions predict answer tokens.
        logits = model(input_ids=ids, use_cache=False, logits_to_keep=n + 1).logits[:, :-1].float()
    else:
        logits = model(input_ids=ids, use_cache=False).logits[:, len(prefix) - 1 : -1].float()
    selected = logits.gather(-1, ids[:, len(prefix) :, None]).squeeze(-1)
    return (selected - logits.logsumexp(-1)).masked_fill(~mask, 0), mask


@torch.no_grad()
def sample(model, tok, prefix, row):
    x = torch.tensor([prefix], device="cuda")
    eos = tok.eos_token_id
    sequences = model.generate(
        input_ids=x,
        attention_mask=torch.ones_like(x),
        do_sample=True,
        top_k=0,
        top_p=1.0,
        temperature=1.0,
        num_return_sequences=4,
        max_new_tokens=160,
        use_cache=True,
        eos_token_id=eos,
        pad_token_id=eos,
        repetition_penalty=1.0,
    )
    answers, rewards = [], []
    for ids in sequences[:, len(prefix) :].tolist():
        stopped = eos in ids
        ids = ids[: ids.index(eos) + 1] if stopped else ids
        answers.append(ids)
        rewards.append(
            score(row, tok.decode(ids[:-1], skip_special_tokens=False)) if stopped else -1.0
        )
    return answers, rewards


def main(method, check, half_lr=False):
    pool, config, info, audit, proof = inputs()
    rng = random.Random(42)
    if check:
        print("verified train-only pairs", sum(pair(row, rng) is not None for row in pool))
        return
    rt.check_environment()
    rt.check_cuda(config)
    torch.manual_seed(42)
    dest = Path("jobs") / ("post-" + method + ("-half-lr" if half_lr else ""))
    dest.mkdir()
    receipt = dict(
        config=config,
        model=info,
        corpus=audit,
        parent=proof,
        method=method,
        qwen_base_precision_policy=rt.QWEN_BASE_PRECISION_POLICY,
        started=time.time(),
        seed=42,
        lr=2.5e-6 if half_lr else 5e-6,
        max_steps=20,
        beta={"dpo": 0.1, "grpo": 0.04, "continued": None}[method],
        source={n: rt.sha256(Path("training") / n) for n in ("post_sft.py", "post_objectives.py")},
        status="running",
        training_executed=False,
    )
    dump(dest / "receipt.json", receipt)
    tok, policy, ref = load(info, proof["path"])
    params = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=receipt["lr"], weight_decay=0)
    eos = tok.eos_token_id
    step = attempts = 0
    for row in pool:
        if step >= 20 or attempts >= 64:
            break
        prefix = tok.apply_chat_template(
            row["messages"][:2], add_generation_prompt=True, enable_thinking=False, tokenize=True
        )
        if len(prefix) > 512 or not row["gold_spans"]:
            continue
        event = {"id": row["id"]}
        if method in ("dpo", "continued"):
            choices = pair(row, rng)
            if not choices:
                continue
            answers = [tok.encode(c, add_special_tokens=False) + [eos] for c in choices]
            if max(map(len, answers)) > 160:
                continue
            rewards = [score(row, c) for c in choices]
        else:
            answers, rewards = sample(policy, tok, prefix, row)
        attempts += 1
        event.update(rewards=rewards, completions=answers)
        if max(rewards) > min(rewards):
            if method == "continued":
                answers = answers[:1]
            if method != "continued" or step == 0:
                with torch.no_grad():
                    reference, _ = logps(ref, prefix, answers, eos)
            current, mask = logps(policy, prefix, answers, eos)
            if step == 0 and not torch.allclose(current.detach(), reference, atol=0.01):
                raise ValueError("reference mismatch")
            if method == "continued":
                loss = -current[0].sum() / mask[0].sum()
            elif method == "dpo":
                loss = dpo(*current.sum(1).chunk(2), *reference.sum(1).chunk(2))
            else:
                # One on-policy update per group. No stale rollout reuse.
                loss = grpo(
                    current, current.detach(), reference, mask, torch.tensor(rewards, device="cuda")
                )
            if not torch.isfinite(loss):
                raise ValueError("nonfinite objective")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            if norm.item() == 0:
                raise ValueError("no gradient")
            optimizer.step()
            step += 1
            event.update(loss=loss.item(), gradient_norm=norm.item())
        event.update(step=step, attempt=attempts)
        with (dest / "events.jsonl").open("a") as out:
            print(json.dumps(event), file=out)
        print(
            "::orx::",
            json.dumps({"phase": method, "m": {"step": step, "attempt": attempts}}),
            flush=True,
        )
    if step < 5:
        raise ValueError("fewer than five informative updates")
    path = dest / "adapter"
    policy.save_pretrained(path, safe_serialization=True)
    files = {f.name: rt.sha256(f) for f in path.iterdir() if f.is_file()}
    if files["adapter_model.safetensors"] == proof["files"]["adapter_model.safetensors"]:
        raise ValueError("unchanged adapter")
    dump(path / "checkpoint-manifest.json", dict(files=files, step=step))
    receipt.update(
        status="complete",
        training_executed=True,
        optimizer_steps=step,
        reached_target=step == 20,
        attempts=attempts,
        finished=time.time(),
        peak_cuda_bytes=torch.cuda.max_memory_allocated(),
    )
    dump(dest / "receipt.json", receipt)
    verify_checkpoint(path, config, info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=["dpo", "grpo", "continued"])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--half-lr", action="store_true")
    args = parser.parse_args()
    if args.check:
        main(args.method, True)
    else:
        with rt.gpu_job_lock():
            main(args.method, False, args.half_lr)
