import argparse
import copy
import hashlib
import json
import math
import platform
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
import transformers
from safetensors.torch import load_file, save_file

if __package__:
    from . import methods, risks, signals
else:
    import methods
    import risks
    import signals

OBJECTIVES = ("ce", "edge", *risks.POST)
PARAMS = dict(
    draws=4,
    edge_weight=3.0,
    secret_weight=6.0,
    partial_weight=0.25,
    kl_weight=0.05,
    reward_weight=0.05,
)


def sources():
    files = [Path(p) for p in (__file__, methods.__file__, risks.__file__, signals.__file__)]
    return {p.name: methods.sha(p) for p in files}


def guard(args):
    if args.deadline is not None and time.time() >= args.deadline:
        raise TimeoutError("Job deadline expired")


def digest(values):
    return hashlib.sha256(json.dumps(values, ensure_ascii=False).encode()).hexdigest()


def subset(held, limit):
    if limit is None or limit >= len(held):
        return held
    groups = defaultdict(list)
    for r in held:
        key = ("pair", r["pair_id"]) if r.get("pair_id") else ("id", r["id"])
        groups[key].append(r)
    result = []

    def priority(key):
        first = any(not r["spans"] for r in groups[key]) and any(
            s["label"] == "SECRET" for r in groups[key] for s in r["spans"]
        )
        return (int(not first), digest(key))

    order = sorted(groups, key=digest)
    first = min(groups, key=priority)
    order.remove(first)
    for key in [first, *order]:
        if len(result) + len(groups[key]) <= limit:
            result.extend(groups[key])
        if len(result) == limit:
            break
    return result


def partition(args):
    validated, data = methods.rows(args.input, args.sha256, "all")
    fit, held = [], []
    units, pairs = {}, Counter()
    held_total = 0
    with args.input.open(encoding="utf-8") as stream:
        for record, line in zip(validated, stream, strict=True):
            r = json.loads(line)
            fold = r["fold"]
            if type(fold) is not int or fold not in (0, 1, 2):
                raise ValueError("Invalid train fold")
            if not isinstance(r["group_id"], str) or not r["group_id"]:
                raise ValueError("Missing train group")
            if any(r[k] != v for k, v in record.items()):
                raise ValueError("Changed training row")
            for key in ("group_id", "pair_id", "family", "code_hash", "structure_hash"):
                unit = r.get(key)
                if unit and units.setdefault((key, unit), fold) != fold:
                    raise ValueError(f"{key} crosses folds")
            if r.get("pair_id"):
                if r["supervision"] != "complete":
                    raise ValueError("Incomplete paired supervision")
                pairs[r["pair_id"]] += 1
            if fold == args.fold:
                held_total += 1
                if r["supervision"] == "complete":
                    held.append(r)
            elif args.mix == "all" or r["supervision"] == "complete":
                fit.append(r)
    methods.verify(args.input, args.sha256)
    if any(n != 2 for n in pairs.values()):
        raise ValueError("Incomplete or repeated pair")
    panel = subset(held, args.eval_limit)
    if not any(r["supervision"] == "complete" for r in fit) or (args.fold >= 0 and not panel):
        raise ValueError("Empty complete training or validation set")
    if panel and (
        not any(not r["spans"] for r in panel)
        or not any(s["label"] == "SECRET" for r in panel for s in r["spans"])
    ):
        raise ValueError("Validation must include clean and secret-bearing controls")
    data.update(
        fold=args.fold,
        mix=args.mix,
        selected=len(fit),
        held=held_total,
        selected_partial=sum(r["supervision"] == "positive_only" for r in fit),
        selected_groups=len({r["group_id"] for r in fit}),
        validation_pool=len(held),
        selected_codepoints=sum(len(r["text"]) for r in fit),
        validation=len(panel),
        fit_id_sha256=digest([r["id"] for r in fit]),
        validation_id_sha256=digest([r["id"] for r in panel]),
    )
    return fit, panel, data


def parent(args, source):
    path = args.parent / "receipt.json"
    methods.verify(path, args.parent_sha256)
    info = json.loads(path.read_text())
    if info["command"] != "train" or info["status"] != "complete" or info["sources"] != source:
        raise ValueError("Unverified run or different training code")
    if args.command == "train":
        if (
            info["args"]["objective"] not in ("ce", "edge")
            or info["input"]["sha256"] != args.sha256
            or any(
                info["args"][k] != getattr(args, k) for k in ("seed", "fold", "arch", "features")
            )
        ):
            raise ValueError("Continuation requires a matching supervised parent")
    elif args.features and not info["args"]["features"]:
        raise ValueError("Cannot enable features on a checkpoint fitted without them")
    methods.verify(args.parent / "weights.safetensors", info["weights_sha256"])
    return info


def options(args):
    if args.command == "train":
        post = args.objective in risks.POST
        if (
            (args.parent is not None) != post
            or (args.parent_sha256 is not None) != post
            or (post and args.mix != "complete")
        ):
            raise ValueError("Incompatible parent or continuation mix")
        scale = 0.25 if post else 1.0
        if args.head_lr is None:
            args.head_lr = scale * (1e-3 if args.arch == "scratch" else 5e-4)
        if args.encoder_lr is None:
            args.encoder_lr = scale * 2e-5
        if args.schedule_steps is None:
            args.schedule_steps = args.steps
        if not (
            0 <= args.seed < 2**32
            and 0 < args.steps <= args.schedule_steps
            and min(args.batch, args.patience, args.eval_every, args.eval_batch) > 0
            and min(args.head_lr, args.encoder_lr, args.edge_weight, args.secret_weight) > 0
            and min(
                args.weight_decay,
                args.partial_weight,
                args.reward_weight,
                args.kl_weight,
                args.min_delta,
            )
            >= 0
            and args.draws >= 2
            and 0 <= args.warmup_fraction < 1
        ):
            raise ValueError("Invalid schedule, losses or optimizer")
        if args.mix == "all" and not args.partial_weight:
            raise ValueError("Choose complete mix to disable partial supervision")
    if (
        args.command in ("train", "validate")
        and args.eval_limit is not None
        and args.eval_limit < 1
    ):
        raise ValueError("Positive validation limit required")


def learning_rate(args, step):
    warm = max(1, math.ceil(args.schedule_steps * args.warmup_fraction))
    if step <= warm:
        return step / warm
    progress = (step - warm) / (args.schedule_steps - warm)
    return 0.55 + 0.45 * math.cos(math.pi * progress)


def optimizer(args, model):
    parts = defaultdict(list)
    for name, p in model.named_parameters():
        parts["encoder" if name.startswith("encoder.") else "head"].append(p)
    if ("encoder" in parts) != (args.arch != "scratch") or not parts["head"]:
        raise ValueError("Unexpected parameter groups")
    groups = [
        dict(params=params, name=name, lr=getattr(args, name + "_lr"))
        for name, params in parts.items()
    ]
    return torch.optim.AdamW(groups, weight_decay=args.weight_decay, fused=True)


def update(args, model, reference, opt, docs, tok, step):
    rates = {}
    for group in opt.param_groups:
        name = group["name"]
        rates[name] = group["lr"] = getattr(args, name + "_lr") * learning_rate(args, step)
    x, targets, stats = signals.batch(docs, tok, "cuda", args.features)
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(*x)
        frozen = None if reference is None else reference(*x)
    loss, terms = risks.objective(
        logits, targets, args.objective, frozen, **{k: getattr(args, k) for k in PARAMS}
    )
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    if norm <= 0:
        raise ValueError("No gradient")
    guard(args)
    opt.step()
    return (
        stats,
        rates,
        dict(loss=loss.item(), gradient=norm.item(), **{k: float(v) for k, v in terms.items()}),
    )


@torch.inference_mode()
def evaluate(args, model, tok, panel):
    previous = model.training
    model.eval()
    try:
        metrics = signals.evaluate(
            model,
            tok,
            panel,
            "cuda",
            features=args.features,
            batch_size=args.eval_batch,
            check=lambda: guard(args),
        )
        if not math.isfinite(metrics["score"]):
            raise ValueError("Invalid validation score")
        json.dumps(metrics, allow_nan=False)
        return metrics
    finally:
        model.train(previous)


@torch.inference_mode()
def probe(args, model, tok, example):
    previous = model.training
    model.eval()
    try:
        inputs, _, _ = signals.batch([example], tok, "cuda", args.features)
        result = model(*inputs).cpu()
        if not torch.isfinite(result).all():
            raise ValueError("Nonfinite checkpoint probe")
        return result
    finally:
        model.train(previous)


def checkpoint(args, info, model, tok, example, metrics, exposure):
    guard(args)
    sample = probe(args, model, tok, example)
    path = args.output / "weights.safetensors"
    temp = path.with_suffix(".partial")
    save_file(model.state_dict(), temp)
    temp.replace(path)
    info.update(
        best_step=info["steps"],
        best_order_sha256=info["order_sha256"],
        best_metrics=metrics,
        best_exposure=dict(exposure),
        weights_sha256=methods.sha(path),
        checkpoint_bytes=path.stat().st_size,
        final=methods.parameter_hash(model),
    )
    methods.dump(args.output / "receipt.json", info)
    return sample


def run_fit(args, info, model, tok, records, panel):
    post = args.objective in risks.POST
    model.train(not post)
    reference = copy.deepcopy(model).eval().requires_grad_(False) if post else None
    opt = optimizer(args, model)
    info.update(
        initial=methods.parameter_hash(model),
        steps=0,
        best_step=None,
        best_metrics=None,
        stop_reason="max_steps",
        evaluations=0,
    )
    methods.dump(args.output / "receipt.json", info)
    torch.manual_seed(args.seed)
    example = min(records, key=lambda r: len(r["text"]))
    seen, groups = set(), set()
    exposure, totals = Counter(), Counter()
    order = hashlib.sha256()
    series = args.output / "steps.jsonl"
    log = args.output / "validation.jsonl"
    last_reset, best, expected, stale = -math.inf, -math.inf, None, 0
    start = time.perf_counter()
    with series.open("x", encoding="utf-8") as steps, log.open("x", encoding="utf-8") as report:
        for step, docs in enumerate(methods.batches(records, args), 1):
            guard(args)
            stats, rates, values = update(args, model, reference, opt, docs, tok, step)
            ids = stats.pop("ids")
            if ids != [r["id"] for r in docs]:
                raise ValueError("Unexpected batch order")
            n = len(ids)
            seen.update(ids)
            groups.update(r["group_id"] for r in docs)
            order.update((digest(ids) + "\n").encode())
            stats["sampled_actions"] = n * args.draws if args.objective.startswith("rl-") else 0
            stats["content_tokens"] = (
                stats["encoder_tokens"] - 2 * stats["windows"] - 128 * (stats["windows"] - n)
                if stats["windows"]
                else 0
            )
            exposure.update(stats)
            exposure["documents"] += n
            exposure["variable_groups"] += int(values.get("variable_groups", 0))
            exposure["unique"], exposure["unique_groups"] = len(seen), len(groups)
            exposure["doc_equivalents"] = exposure["documents"] / len(records)
            for k, v in values.items():
                totals[k] += v if k == "variable_groups" else v * n
            info["steps"] = step
            info["order_sha256"] = order.hexdigest()
            entry = dict(
                step=step,
                ids=ids,
                rates=rates,
                **stats,
                **values,
                elapsed=time.perf_counter() - start,
            )
            print(json.dumps(entry, allow_nan=False), file=steps, flush=True)
            if args.fold == -1:
                if step == args.steps:
                    expected = checkpoint(args, info, model, tok, example, None, exposure)
                continue
            if step % args.eval_every and step != args.steps:
                continue
            guard(args)
            metrics = evaluate(args, model, tok, panel)
            info["evaluations"] += 1
            score = metrics["score"]
            improved = score > best
            if improved:
                best = score
                expected = checkpoint(args, info, model, tok, example, metrics, exposure)
            if score > last_reset + args.min_delta:
                last_reset, stale = score, 0
            else:
                stale += 1
            event = dict(
                step=step,
                metrics=metrics,
                best=improved,
                stale=stale,
                elapsed=time.perf_counter() - start,
            )
            print(json.dumps(event, allow_nan=False), file=report, flush=True)
            print(json.dumps(event, allow_nan=False), flush=True)
            if stale >= args.patience and step < args.steps:
                info["stop_reason"] = "patience"
                break
    guard(args)
    if expected is None or info["initial"] == info["final"]:
        raise ValueError("Missing or unchanged selected checkpoint")
    path = args.output / "weights.safetensors"
    methods.verify(path, info["weights_sha256"])
    model.load_state_dict(load_file(path))
    actual = probe(args, model, tok, example)
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-5)
    if methods.parameter_hash(model) != info["final"] or not torch.equal(
        actual.argmax(-1), expected.argmax(-1)
    ):
        raise ValueError("Selected checkpoint failed reload")
    info.update(
        reload_delta=float((actual - expected).abs().max()),
        exposure=dict(exposure),
        training_seconds=time.perf_counter() - start,
        steps_sha256=methods.sha(series),
        informative=not args.objective.startswith("rl-")
        or (args.reward_weight > 0 and info["best_exposure"]["variable_groups"] > 0),
        informative_all=not args.objective.startswith("rl-")
        or (args.reward_weight > 0 and exposure["variable_groups"] > 0),
        validation_sha256=methods.sha(log),
        means={k: v / exposure["documents"] for k, v in totals.items()},
    )


@torch.inference_mode()
def predict(args, info, model, tok, records):
    model.eval()
    path = args.output / "predictions.jsonl"
    tmp = path.with_suffix(".partial")
    durations = []
    with tmp.open("x", encoding="utf-8") as stream:
        for r in records:
            guard(args)
            torch.cuda.synchronize()
            start = time.perf_counter()
            x, _, _ = signals.batch([r], tok, "cuda", info["features"])
            logits = model(*x)[0]
            if logits.shape[0] != len(r["text"]) or not torch.isfinite(logits).all():
                raise ValueError("Invalid prediction")
            result = dict(id=r["id"], spans=methods.decode(logits.argmax(-1).tolist()))
            torch.cuda.synchronize()
            durations.append((time.perf_counter() - start) * 1000)
            print(json.dumps(result), file=stream)
    guard(args)
    tmp.replace(path)
    durations.sort()
    info.update(
        predictions_sha256=methods.sha(path),
        predictions=len(records),
        p50_ms=durations[math.ceil(0.5 * len(records)) - 1],
        p95_ms=durations[math.ceil(0.95 * len(records)) - 1],
    )


def execute(args):
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / "receipt.json"
    info = dict(
        status="started",
        command=args.command,
        started=time.time(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        transformers=transformers.__version__,
        python=platform.python_version(),
        sources=sources(),
        runner_sha256=methods.sha(Path(__file__)),
        args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    )
    try:
        guard(args)
        methods.dump(path, info)
        if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported(
            including_emulation=False
        ):
            raise RuntimeError("One native BF16-capable CUDA GPU required")
        torch.cuda.reset_peak_memory_stats()
        info.update(
            gpu=torch.cuda.get_device_name(), vram=torch.cuda.get_device_properties(0).total_memory
        )
        previous = None if args.parent is None else parent(args, info["sources"])
        if args.command == "train":
            docs, panel, info["input"] = partition(args)
            settings = vars(args)
        else:
            docs, info["input"] = methods.rows(args.input, args.sha256, None)
            settings = previous["args"]
        arch, seed, features = (settings[k] for k in ("arch", "seed", "features"))
        info.update(arch=arch, seed=seed, features=features, labels=methods.LABELS)
        if arch != "scratch":
            info["revision"] = methods.REVISION
        guard(args)
        model, tok = signals.build(arch, args.encoder, seed, "cuda", features)
        info["parameters"] = sum(p.numel() for p in model.parameters())
        if previous is not None:
            model.load_state_dict(load_file(args.parent / "weights.safetensors"))
            if methods.parameter_hash(model) != previous["final"]:
                raise ValueError("Checkpoint parameters differ")
            info["parent_weights_sha256"] = previous["weights_sha256"]
        guard(args)
        if args.command == "train":
            run_fit(args, info, model, tok, docs, panel)
        else:
            predict(args, info, model, tok, docs)
        if info["sources"] != sources():
            raise ValueError("Training sources changed")
        guard(args)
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
        methods.dump(path, info)
    return info


@torch.inference_mode()
def smoke(args):
    torch.set_num_threads(2)
    arch = "scratch" if args.encoder is None else "encoder"
    model, tok = signals.build(arch, args.encoder, 42, "cpu", args.features)
    model.eval()
    text = "Проверь e\u0301🧩\r\n" + "x!" * 510 + 'token="fixture-42"'
    start = text.index("fixture")
    pair = [
        dict(
            id="fixture",
            text=text,
            supervision="complete",
            spans=[dict(start=start, end=start + 10, label="SECRET")],
        ),
        dict(id="clean", text='print("ok")', supervision="complete", spans=[]),
    ]
    x, targets, stats = signals.batch(pair, tok, "cpu", args.features)
    logits = model(*x)
    losses = {}
    for arm in OBJECTIVES:
        ref = logits if arm in risks.POST else None
        losses[arm] = risks.objective(logits, targets, arm, ref)[0].item()
    _, partial, other = signals.batch(
        [dict(pair[0], supervision="positive_only")], tok, "cpu", args.features
    )
    for arm in ("ce", "edge"):
        losses[arm + "_partial"] = risks.objective(logits[:1], partial, arm)[0].item()
    metrics = signals.evaluate(model, tok, pair, "cpu", features=args.features)
    return dict(
        status="preflight",
        device="cpu",
        architecture=arch,
        features=args.features,
        torch=torch.__version__,
        transformers=transformers.__version__,
        sources=sources(),
        parameters=sum(p.numel() for p in model.parameters()),
        inputs=stats,
        partial=other,
        losses=losses,
        fixture_metrics=metrics,
        backward_calls=0,
        optimizer_steps=0,
    )


def parse(argv=None):
    cli = argparse.ArgumentParser()
    sub = cli.add_subparsers(dest="command", required=True)
    for name in ("smoke", "validate", "train", "predict"):
        p = sub.add_parser(name)
        if name != "validate":
            p.add_argument("--encoder", type=Path)
            p.add_argument("--features", action="store_true")
        if name == "smoke":
            continue
        p.add_argument("--input", type=Path, required=True)
        p.add_argument("--sha256", required=True)
        if name != "predict":
            p.add_argument("--fold", type=int, choices=(-1, 0, 1, 2), required=True)
            p.add_argument("--eval-limit", type=int)
            p.add_argument("--mix", choices=("complete", "all"), default="complete")
        if name == "validate":
            continue
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--parent", type=Path, required=name == "predict")
        p.add_argument("--parent-sha256", required=name == "predict")
        p.add_argument("--deadline", type=methods.finite)
        if name == "train":
            p.add_argument("--arch", choices=methods.ARCH, required=True)
            p.add_argument("--objective", choices=OBJECTIVES, required=True)
            p.add_argument("--seed", type=int, required=True)
            p.add_argument("--steps", type=int, required=True)
            p.add_argument("--schedule-steps", type=int)
            p.add_argument("--batch", type=int, default=4)
            p.add_argument("--eval-every", type=int, default=100)
            p.add_argument("--eval-batch", type=int, default=4)
            p.add_argument("--patience", type=int, default=5)
            p.add_argument("--min-delta", type=methods.finite, default=0.0)
            p.add_argument("--head-lr", type=methods.finite)
            p.add_argument("--encoder-lr", type=methods.finite)
            p.add_argument("--weight-decay", type=methods.finite, default=0.01)
            p.add_argument("--warmup-fraction", type=methods.finite, default=0.05)
            for key, default in PARAMS.items():
                p.add_argument(
                    "--" + key.replace("_", "-"),
                    default=default,
                    type=int if key == "draws" else methods.finite,
                )
    args = cli.parse_args(argv)
    options(args)
    return args


def main():
    args = parse()
    if args.command == "smoke":
        result = smoke(args)
    elif args.command == "validate":
        _, _, result = partition(args)
    else:
        result = execute(args)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
