import argparse
import copy
import hashlib
import json
import math
import platform
import random
import time
from pathlib import Path

import torch
import transformers
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoConfig, AutoModel, AutoTokenizer

LABELS = (
    "O",
    "SECRET",
    "CONTACT_EMAIL",
    "CONTACT_PHONE",
    "PERSON",
    "ADDRESS",
    "GOVERNMENT_ID",
    "FINANCIAL_ID",
    "CLIENT_ID",
    "PRIVATE_ORG",
    "PRIVATE_LOCATION_OR_PATH",
)
ARCH = ("encoder", "random", "scratch")
POST = ("continue", "rl-coverage", "rl-boundary", "expected-coverage")
DRAWS = 4
REVISION = "abc32620dd4f6ab06f5fbe905dc25f310618e09f"
FILES = {
    "config.json": "3b0eea47c4734682370b66dbd73d655f1100387f683d7c69015f33aa1bac1be9",
    "tokenizer.json": "197d4cc5406ee12cc50c8b5511f2393cc32d9db321545979ce041c1199178356",
    "tokenizer_config.json": "ea349495764b24570b4560fe2e4a557e5c0a47e6bce782c2409b1d6445cf8633",
    "special_tokens_map.json": "baec30ea10906f16adb8c18af7a34023002c1746542612b8b41c9f09e1351351",
    "pytorch_model.bin": "be7c9ce2af947fb5bb17a3bc919552f898c5ef4164bf0a7190cf25a0f98f85b6",
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Digest mismatch for {path.name}")


def dump(path, result):
    part = path.with_suffix(".tmp")
    part.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    part.replace(path)


def rows(path, digest, mix):
    verify(path, digest)
    ids = set()
    selected = []
    counts = dict(complete=0, positive_only=0, blind=0)
    with path.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if not isinstance(r["id"], str) or not r["id"] or r["id"] in ids:
                raise ValueError("Invalid or repeated ID")
            ids.add(r["id"])
            if not isinstance(r["text"], str) or not r["text"].encode("utf-8"):
                raise ValueError("Invalid document")
            if mix is None:
                if set(r) != {"id", "text"}:
                    raise ValueError("Blind input requires only id and text")
                counts["blind"] += 1
                selected.append(r)
                continue
            if r["split"] != "train" or r["supervision"] not in ("complete", "positive_only"):
                raise ValueError("Expected only train supervision")
            if not isinstance(r["spans"], list) or (
                r["supervision"] == "positive_only" and not r["spans"]
            ):
                raise ValueError("Invalid supervision")
            end = 0
            for span in r["spans"]:
                i, j = span["start"], span["end"]
                if (
                    type(i) is not int
                    or type(j) is not int
                    or not end <= i < j <= len(r["text"])
                    or span["label"] not in LABELS[1:]
                ):
                    raise ValueError("Invalid, unsorted or overlapping spans")
                end = j
            counts[r["supervision"]] += 1
            if mix == "all" or r["supervision"] == "complete":
                selected.append({k: r[k] for k in ("id", "text", "spans", "supervision")})
    if not selected or (mix is not None and not counts["complete"]):
        raise ValueError("Empty input or missing complete controls")
    verify(path, digest)
    return selected, dict(
        counts=counts,
        selected=len(selected),
        codepoints=sum(len(r["text"]) for r in selected),
        max_codepoints=max(len(r["text"]) for r in selected),
        sha256=digest,
        mix=mix,
    )


def tags(row):
    y = [0] * len(row["text"])
    for s in row.get("spans", ()):
        i, j = s["start"], s["end"]
        code = 2 * LABELS.index(s["label"])
        y[i:j] = [code - 1] + [code] * (j - i - 1)
    return y


def decode(sequence):
    result = []
    previous = 0
    for i, t in enumerate(sequence):
        kind = (t + 1) // 2
        if kind:
            if kind != previous or t % 2:
                result.append(dict(start=i, end=i + 1, label=LABELS[kind]))
            else:
                result[-1]["end"] = i + 1
        previous = kind
    return result


def build(arch, path, seed, device):
    if (arch == "scratch") != (path is None):
        raise ValueError("Only scratch runs without --encoder")
    tok = encoder = None
    if path is not None:
        for name, digest in FILES.items():
            if arch == "encoder" or name != "pytorch_model.bin":
                verify(path / name, digest)
        if any((path / n).exists() for n in ("adapter_config.json", "added_tokens.json")):
            raise ValueError("Unpinned model augmentation")
        opts = dict(local_files_only=True, trust_remote_code=False)
        tok = AutoTokenizer.from_pretrained(path, **opts, use_fast=True)
        if not tok.is_fast or (tok.bos_token_id, tok.eos_token_id, tok.pad_token_id) != (2, 1, 0):
            raise ValueError("Unexpected tokenizer")
        cfg = AutoConfig.from_pretrained(path, **opts, reference_compile=False)
        torch.manual_seed(seed)
        if arch == "encoder":
            encoder, info = AutoModel.from_pretrained(
                path,
                config=cfg,
                **opts,
                weights_only=True,
                use_safetensors=False,
                attn_implementation="sdpa",
                output_loading_info=True,
            )
            if info["missing_keys"] or info["mismatched_keys"] or info["error_msgs"]:
                raise ValueError("Incomplete pretrained encoder")
        else:
            encoder = AutoModel.from_config(cfg, attn_implementation="sdpa")
    torch.manual_seed(seed + 1000)
    return Tagger(encoder).to(device), tok


def windows(ids, offsets, chars, chunks):
    if not ids or len(ids) != len(offsets):
        raise ValueError("Tokenizer returned no aligned tokens")
    owner = [None] * len(ids)
    for start in range(0, len(ids), 382):
        stop = min(start + 510, len(ids))
        for t in range(start, stop):
            if owner[t] is None or t >= start + 64:
                owner[t] = (len(chunks), t - start + 1)
        chunks.append([2] + ids[start:stop] + [1])
        if stop == len(ids):
            break
    positions = [None] * len(chars)
    for t, (a, b) in enumerate(offsets):
        if not 0 <= a <= b <= len(chars):
            raise ValueError("Invalid encoder offsets")
        for j in range(a, b):
            if positions[j] is None:
                positions[j] = owner[t]
                chars[j][3:] = [530 + min(15, j - a), 547 + min(15, b - 1 - j)]
    fallback = next((p for p in reversed(positions) if p is not None), None)
    if fallback is None:
        raise ValueError("No character mapped to encoder")
    for j in reversed(range(len(chars))):
        if positions[j] is None:
            positions[j] = fallback
        else:
            fallback = positions[j]
    return positions


def batch(documents, tok, device):
    texts = [r["text"] for r in documents]
    frames, mapping, chars = [], [], []
    if tok is not None:
        enc = tok(texts, return_offsets_mapping=True, add_special_tokens=False, truncation=False)
    for i, text in enumerate(texts):
        features = [
            [n & 255, 256 + ((n >> 8) & 255), 512 + (n >> 16), 546, 563] for n in map(ord, text)
        ]
        if tok is not None:
            mapping.append(windows(enc["input_ids"][i], enc["offset_mapping"][i], features, frames))
        chars.append(features)

    def pad(values, fill=0):
        tensors = [torch.tensor(v, dtype=torch.long) for v in values]
        return pad_sequence(tensors, batch_first=True, padding_value=fill).to(device)

    tokens = None
    if frames:
        ids = pad(frames)
        mask = pad([[1] * len(frame) for frame in frames])
        indices = pad([[k * ids.shape[1] + t for k, t in row] for row in mapping])
        tokens = (ids, mask, indices)
    y = pad([tags(r) for r in documents], -1)
    partial = torch.tensor(
        [r.get("supervision") == "positive_only" for r in documents], device=device
    )
    supervised = (y >= 0) & (~partial[:, None] | (y > 0))
    x = (pad(chars), y >= 0, tokens)
    stats = dict(
        ids=[r["id"] for r in documents],
        codepoints=sum(map(len, texts)),
        windows=len(frames),
        encoder_tokens=sum(map(len, frames)),
        supervised=int(supervised.sum()),
        partial=int(partial.sum()),
    )
    return x, (y.clamp_min(0), supervised, partial), stats


class Tagger(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.char = nn.Embedding(564, 64)
        self.conv = nn.ModuleList(
            nn.Conv1d(64, 64, 5, padding=2 * d, dilation=d) for d in (1, 2, 4, 8, 16, 32)
        )
        self.norm = nn.ModuleList(nn.LayerNorm(64) for _ in self.conv)
        self.head = nn.Linear(64, 2 * len(LABELS) - 1)
        if encoder is not None:
            self.projection = nn.Linear(encoder.config.hidden_size, 64)

    def forward(self, chars, valid, tokens):
        h = self.char(chars).mean(2)
        if self.encoder is not None:
            ids, mask, index = tokens
            z = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
            h = h + self.projection(z).flatten(0, 1)[index]
        keep = valid.unsqueeze(-1)
        h = h * keep
        for layer, norm in zip(self.conv, self.norm, strict=True):
            h = norm(h + F.gelu(layer(h.transpose(1, 2)).transpose(1, 2))) * keep
        return self.head(h).float()


def boundaries(action):
    category = (action + 1) // 2
    new = (category > 0) & ((action % 2 == 1) | (category != F.pad(category[..., :-1], (1, 0))))
    end = (category > 0) & (F.pad(new[..., 1:], (0, 1)) | (F.pad(category[..., 1:], (0, 1)) == 0))
    return category, new, end


def supervised_loss(logp, y, known, partial, edge):
    weight = torch.where((y == 1) | (y == 2), 6.0, torch.where(y > 0, 3.0, 1.0))
    if edge:
        _, begin, end = boundaries(y)
        focus = begin | end | F.pad(begin[:, 1:], (0, 1)) | F.pad(end[:, :-1], (1, 0))
        weight = weight * (1 + 2 * focus)
    weight = weight * known
    losses = -logp.gather(-1, y.unsqueeze(-1)).squeeze(-1)
    per_doc = (losses * weight).sum(1) / weight.sum(1).clamp_min(1)
    return (per_doc * torch.where(partial, 0.25, 1.0)).mean()


def reward(actions, y, valid, exact):
    true, gs, ge = boundaries(y[:, None])
    pred, ps, pe = boundaries(actions.masked_fill(~valid[:, None], 0))
    positive = true > 0
    masked = pred > 0
    negatives = valid[:, None] & ~positive
    recall = torch.where(
        positive.any(-1),
        (masked & positive).sum(-1) / positive.sum(-1).clamp_min(1),
        (~masked.any(-1)).float(),
    )
    protected = ~((true == 1) & ~masked).any(-1)
    excess = (masked & negatives).sum(-1) / negatives.sum(-1).clamp_min(1)
    coverage = 0.45 * recall + 0.30 * protected + 0.25 * (1 - excess)
    if not exact:
        return coverage
    group = gs.long().cumsum(-1).expand_as(pred)
    wrong = positive & ((pred != true) | (ps != gs) | (pe != ge))
    errors = pred.new_zeros((*pred.shape[:-1], pred.shape[-1] + 1))
    errors.scatter_add_(-1, group, wrong.long())
    hit = gs & (errors.gather(-1, group) == 0)

    def f1(gold, guessed):
        total = gold.sum(-1) + guessed.sum(-1)
        return torch.where(total > 0, 2 * (hit & gold).sum(-1) / total.clamp_min(1), 1.0)

    return 0.50 * coverage + 0.25 * f1(gs, ps) + 0.25 * f1(gs & (true == 1), ps & (pred == 1))


def expected_coverage(logp, y, known):
    log_mask = -F.softplus(logp[..., 0] - logp[..., 1:].logsumexp(-1))
    q = log_mask.exp()
    positive = y > 0
    secret = (y == 1) | (y == 2)
    negative = known & ~positive
    recall = torch.where(
        positive.any(1),
        (q * positive).sum(1) / positive.sum(1).clamp_min(1),
        (logp[..., 0] * known).sum(1).exp(),
    )
    protected = (log_mask * secret).sum(1).exp()
    excess = (q * negative).sum(1) / negative.sum(1).clamp_min(1)
    return 0.45 * recall + 0.30 * protected + 0.25 * (1 - excess)


def objective(logits, targets, arm, frozen=None):
    y, known, partial = targets
    logp = logits.log_softmax(-1)
    ce = supervised_loss(logp, y, known, partial, arm == "edge")
    metrics = dict(ce=ce.detach())
    if arm not in POST:
        return ce, metrics
    if partial.any() or frozen is None:
        raise ValueError("Post-training requires complete supervision and a frozen reference")
    kl = (logp.exp() * (logp - frozen.detach().log_softmax(-1))).sum(-1)
    kl = ((kl * known).sum(1) / known.sum(1)).mean()
    value = ce + 0.05 * kl
    metrics["kl"] = kl.detach()
    if arm == "expected-coverage":
        expected = expected_coverage(logp, y, known).mean()
        value = value - 0.05 * expected
        metrics["expected_reward"] = expected.detach()
    if arm.startswith("rl-"):
        sample = torch.multinomial(logp.detach().exp().flatten(0, 1), DRAWS, replacement=True)
        sample = sample.view(*y.shape, DRAWS)
        scores = reward(sample.transpose(1, 2), y, known, arm == "rl-boundary")
        advantage = (scores * DRAWS - scores.sum(1, keepdim=True)) / (DRAWS - 1)
        joint = (logp.gather(-1, sample) * known.unsqueeze(-1)).sum(1)
        pg = -(advantage * joint).mean()
        value = value + 0.05 * pg
        metrics.update(
            reward=scores.mean(),
            reward_sd=scores.std(1, unbiased=False).mean(),
            variable_groups=(scores.amax(1) > scores.amin(1)).sum(),
            policy=pg.detach(),
        )
    return value, metrics


def check_budget(args):
    remaining = args.deadline - time.time()
    money = (args.spent_usd, args.allowance_usd, args.balance_usd, args.rate_usd)
    if not (
        all(math.isfinite(x) and x >= 0 for x in money)
        and 0 < remaining <= 7200
        and args.rate_usd > 0
        and remaining * args.rate_usd / 3600 <= args.allowance_usd <= 2
        and args.spent_usd + args.allowance_usd <= 10
        and args.balance_usd - args.allowance_usd >= 30
    ):
        raise RuntimeError("Expired deadline or insufficient budget within the 40 USD campaign")


def parent_info(args):
    verify(args.parent / "receipt.json", args.parent_sha256)
    parent = json.loads((args.parent / "receipt.json").read_text())
    if (
        parent["status"] != "complete"
        or parent["command"] != "train"
        or parent["runner_sha256"] != sha(Path(__file__))
    ):
        raise ValueError("Incompatible checkpoint")
    if args.command == "train" and (
        parent["input"]["sha256"] != args.sha256
        or parent["seed"] != args.seed
        or parent["arch"] != args.arch
        or parent["args"]["objective"] not in ("ce", "edge")
    ):
        raise ValueError("Unmatched supervised checkpoint")
    verify(args.parent / "weights.safetensors", parent["weights_sha256"])
    return parent


def parameter_hash(model):
    h = hashlib.sha256()
    for name, value in model.named_parameters():
        h.update(name.encode())
        h.update(memoryview(value.detach().cpu().contiguous().numpy()).cast("B"))
    return h.hexdigest()


def batches(records, args):
    rng = random.Random(args.seed)
    done = 0
    while done < args.steps:
        order = list(range(len(records)))
        rng.shuffle(order)
        for k in range(0, len(order), args.batch):
            yield [records[i] for i in order[k : k + args.batch]]
            done += 1
            if done == args.steps:
                return


def train(args, info, records, model, tok):
    arm = args.objective
    post = arm in POST
    model.train(not post)
    reference = copy.deepcopy(model).eval().requires_grad_(False) if post else None
    scale = 0.25 if post else 1.0
    rates = dict(head=scale * (1e-3 if args.arch == "scratch" else 5e-4))
    if model.encoder is not None:
        rates["encoder"] = scale * 2e-5
    groups = [
        dict(
            params=[
                v
                for n, v in model.named_parameters()
                if n.startswith("encoder.") == (k == "encoder")
            ],
            lr=lr,
        )
        for k, lr in rates.items()
    ]
    opt = torch.optim.AdamW(groups, weight_decay=0.01, fused=True)
    info.update(initial=parameter_hash(model), rates=rates, steps=0)
    dump(args.output / "receipt.json", info)
    torch.manual_seed(args.seed)
    seen = set()
    exposure = dict(documents=0, codepoints=0, windows=0, encoder_tokens=0, supervised=0, partial=0)
    totals = {}
    progress = args.output / "steps.jsonl"
    start = time.perf_counter()
    with progress.open("x", encoding="utf-8") as f:
        for step, docs in enumerate(batches(records, args), 1):
            check_budget(args)
            x, target, stats = batch(docs, tok, "cuda")
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(*x)
                frozen = None if reference is None else reference(*x)
            loss, terms = objective(logits, target, arm, frozen)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            if norm <= 0:
                raise ValueError("Zero gradient")
            check_budget(args)
            opt.step()
            ids = stats.pop("ids")
            seen.update(ids)
            exposure["documents"] += len(ids)
            for k, v in stats.items():
                exposure[k] += v
            values = {k: float(v) for k, v in terms.items()}
            for k, v in values.items():
                totals[k] = totals.get(k, 0) + v * (1 if k == "variable_groups" else len(ids))
            info["steps"] = step
            entry = dict(
                step=step,
                ids=ids,
                **stats,
                loss=loss.item(),
                gradient=norm.item(),
                elapsed=time.perf_counter() - start,
                **values,
            )
            print(json.dumps(entry, allow_nan=False), file=f, flush=True)
    check_budget(args)
    info["exposure"] = dict(
        **exposure, unique=len(seen), doc_equivalents=exposure["documents"] / len(records)
    )
    info["training_seconds"] = time.perf_counter() - start
    info["means"] = {k: v / exposure["documents"] for k, v in totals.items()}
    info["steps_sha256"] = sha(progress)
    if arm.startswith("rl-") and totals["variable_groups"] == 0:
        raise RuntimeError("No sampled reward variation")
    info["final"] = parameter_hash(model)
    if info["initial"] == info["final"]:
        raise RuntimeError("No parameter update")
    weights = args.output / "weights.safetensors"
    save_file(model.state_dict(), weights)
    info["weights_sha256"] = sha(weights)
    with torch.inference_mode():
        model.eval()
        expected = model(*x)
        model.load_state_dict(load_file(weights))
        actual = model(*x)
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-5)
        if parameter_hash(model) != info["final"]:
            raise ValueError("Reload mismatch")
        info["reload_delta"] = float((actual - expected).abs().max())


@torch.inference_mode()
def predict(args, info, records, model, tok):
    model.eval()
    timings = []
    windows_seen = 0
    partial = args.output / "predictions.part"
    with partial.open("x", encoding="utf-8") as stream:
        for record in records:
            check_budget(args)
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            x, _, stats = batch([record], tok, "cuda")
            windows_seen += stats["windows"]
            logits = model(*x)[0]
            if logits.shape[0] != len(record["text"]) or not torch.isfinite(logits).all():
                raise ValueError("Invalid prediction")
            result = dict(id=record["id"], spans=decode(logits.argmax(-1).tolist()))
            torch.cuda.synchronize()
            timings.append((time.perf_counter_ns() - start) / 1e6)
            print(json.dumps(result, allow_nan=False), file=stream)
    check_budget(args)
    path = args.output / "predictions.jsonl"
    partial.replace(path)
    timings.sort()
    info.update(
        windows=windows_seen,
        predictions=len(records),
        predictions_sha256=sha(path),
        p50_ms=timings[math.ceil(0.5 * len(records)) - 1],
        p95_ms=timings[math.ceil(0.95 * len(records)) - 1],
    )


def execute(args):
    training = args.command == "train"
    if training and (
        (args.objective in POST) != (args.parent is not None)
        or (args.parent is None) != (args.parent_sha256 is None)
        or (args.objective in POST and args.mix != "complete")
        or not 1 <= args.steps <= 100000
        or not 1 <= args.batch <= 16
    ):
        raise ValueError("Invalid continuation, exposure or supervision")
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / "receipt.json"
    info = dict(
        command=args.command,
        status="started",
        started=time.time(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        transformers=transformers.__version__,
        python=platform.python_version(),
        runner_sha256=sha(Path(__file__)),
        args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    )
    try:
        check_budget(args)
        dump(path, info)
        if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported(
            including_emulation=False
        ):
            raise RuntimeError("One BF16-capable CUDA GPU required")
        info.update(
            gpu=torch.cuda.get_device_name(), vram=torch.cuda.get_device_properties(0).total_memory
        )
        torch.cuda.reset_peak_memory_stats()
        records, data = rows(args.input, args.sha256, args.mix if training else None)
        parent = None if args.parent is None else parent_info(args)
        arch = args.arch if training else parent["arch"]
        seed = args.seed if training else parent["seed"]
        info.update(input=data, arch=arch, seed=seed, labels=LABELS)
        if arch != "scratch":
            info["revision"] = REVISION
        check_budget(args)
        model, tok = build(arch, args.encoder, seed, "cuda")
        info["parameters"] = sum(p.numel() for p in model.parameters())
        if parent:
            model.load_state_dict(load_file(args.parent / "weights.safetensors"))
            if parameter_hash(model) != parent["final"]:
                raise ValueError("Unexpected checkpoint state")
            info["parent_weights_sha256"] = parent["weights_sha256"]
        check_budget(args)
        if training:
            train(args, info, records, model, tok)
        else:
            predict(args, info, records, model, tok)
        verify(Path(__file__), info["runner_sha256"])
        check_budget(args)
        info.update(
            status="complete",
            peak_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),
        )
    except BaseException as exc:
        info.update(status="failed", failure=type(exc).__name__)
        raise
    finally:
        info["finished"] = time.time()
        dump(path, info)
    return info


@torch.inference_mode()
def smoke(path):
    torch.set_num_threads(2)
    model, tok = build("scratch" if path is None else "encoder", path, 42, "cpu")
    model.eval()
    text = "А\u0301🙂\r\n" + "x!" * 510 + "🔒 пример ‹demo-fake-42› end"
    i = text.index("demo")
    docs = [
        dict(
            id="invented",
            text=text,
            spans=[dict(start=i, end=i + 12, label="SECRET")],
            supervision="complete",
        ),
        dict(id="clean", text="Use fixture_name.", spans=[], supervision="complete"),
    ]
    x, target, stats = batch(docs, tok, "cpu")
    logits = model(*x)
    losses = {}
    for arm in ("ce", "edge", *POST):
        value, _ = objective(logits, target, arm, logits)
        losses[arm] = value.item()
    partial = [dict(docs[0], supervision="positive_only")]
    _, known, stats_partial = batch(partial, tok, "cpu")
    for arm in ("ce", "edge"):
        value, _ = objective(logits[:1], known, arm)
        losses[arm + "_partial"] = value.item()
    if not all(map(math.isfinite, losses.values())) or not torch.isfinite(logits).all():
        raise ValueError("Nonfinite forward pass")
    return dict(
        status="preflight",
        architecture="scratch" if path is None else "encoder",
        device="cpu",
        torch=torch.__version__,
        transformers=transformers.__version__,
        inputs=stats,
        partial=stats_partial,
        losses=losses,
        optimizer_steps=0,
        backward_calls=0,
        logits_shape=list(logits.shape),
        parameters=sum(p.numel() for p in model.parameters()),
        runner_sha256=sha(Path(__file__)),
    )


def finite(s):
    v = float(s)
    if not math.isfinite(v):
        raise argparse.ArgumentTypeError("A finite amount is required")
    return v


def main():
    cli = argparse.ArgumentParser()
    sub = cli.add_subparsers(dest="command", required=True)
    for name in ("smoke", "validate", "train", "predict"):
        p = sub.add_parser(name)
        if name != "validate":
            p.add_argument("--encoder", type=Path)
        if name == "smoke":
            continue
        p.add_argument("--input", type=Path, required=True)
        p.add_argument("--sha256", required=True)
        if name != "predict":
            p.add_argument("--mix", choices=("complete", "all"), default="complete")
        if name == "validate":
            continue
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--parent", type=Path, required=name == "predict")
        p.add_argument("--parent-sha256", required=name == "predict")
        p.add_argument("--deadline", type=int, required=True)
        for key in ("rate", "allowance", "spent", "balance"):
            p.add_argument("--" + key + "-usd", type=finite, required=True)
        if name == "train":
            p.add_argument("--arch", choices=ARCH, required=True)
            p.add_argument("--objective", choices=("ce", "edge", *POST), required=True)
            p.add_argument("--seed", type=int, choices=(42, 43, 44), required=True)
            p.add_argument("--steps", type=int, required=True)
            p.add_argument("--batch", type=int, default=4)
    args = cli.parse_args()
    if args.command == "smoke":
        result = smoke(args.encoder)
    elif args.command == "validate":
        _, result = rows(args.input, args.sha256, args.mix)
    else:
        result = execute(args)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
