import argparse
import copy
import hashlib
import json
import math
import os
import platform
import time
from collections import Counter
from pathlib import Path

import torch
import transformers
from safetensors.torch import load_file, save_file

if __package__:
    from . import adaptive, campaign, design, methods, risks, signals
else:
    import adaptive
    import campaign
    import design
    import methods
    import risks
    import signals

RELEASE = "6d6858602f2cc86bfc14a196791657f691631bc1fa9b19caa2439d626fa3392d"
PARENTS = (
    "d46dde3a1d187bb1b7c9bc02038925d2cd1ca417c6b184be07cfac8c0b0b687e",
    "51378c8d17396ec88f2e53d193dafaf52b77f81e911a1afc5694eb8b94339d17",
    "4d27cbd4d4a7f03bb2199cb1cfea58758a682c1d85752f2bccb60f1308bcf788",
)
SETTINGS = ("P0", "P1", "P2", "P3", "C0", "C3")


def configuration(fold, setting):
    if fold not in design.FOLDS or setting not in SETTINGS:
        raise ValueError("Unknown fold or setting")
    arm = "R02" if setting.startswith("P") else "R00"
    cfg = design.settings(arm, h="H4", p="P" + setting[1])
    cfg.update(design.horizon((30574, 30548, 30546)[fold], True, "full"))
    cfg.update(seed=42, fold=fold, patience=5)
    return cfg


def resolve(request):
    methods.verify(campaign.HERE / "SHA256SUMS", RELEASE)
    bundle, release = campaign.verify_bundle()
    if release != RELEASE:
        raise ValueError("Release changed")
    job = request.jobs / f"compare-S01-f{request.fold}"
    seal = campaign.load(job / "verified.json")
    if seal != dict(
        release=release, attempt=1, temporary=False, receipt_sha256=PARENTS[request.fold]
    ):
        raise ValueError("Expected the frozen S01 parent")
    parent = job / "trial-1"
    methods.verify(parent / "receipt.json", PARENTS[request.fold])
    cfg = configuration(request.fold, request.setting)
    args = adaptive.parse(campaign.arguments(cfg, request.out, parent, None))
    if args.parent_sha256 != PARENTS[request.fold]:
        raise ValueError("Parent receipt changed")
    return args, bundle["inputs"][f"{request.fold}/complete/None"]


def sync(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def record(out, info):
    path = out / "receipt.json"
    methods.dump(path, info)
    sync(path)
    sync(out)


def objective(args, logits, targets, frozen):
    risks._validate(
        logits, targets, args.objective, frozen, **{k: getattr(args, k) for k in adaptive.PARAMS}
    )
    y, known, partial = targets
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    logp = logits.log_softmax(-1)
    ce = risks._supervised(
        logp, y, known, partial, False, args.edge_weight, args.partial_weight, args.secret_weight
    )
    reference = frozen.detach().to(logp.dtype).log_softmax(-1)
    kl = (logp.exp() * (logp - reference)).sum(-1)
    kl = ((kl * known).sum(1) / known.sum(1)).mean()
    anchor = ce + args.kl_weight * kl
    terms = dict(ce=ce.detach(), kl=kl.detach())
    secret = ((y == 1) | (y == 2)).any(1)

    def active(value):
        grad = torch.autograd.grad(value * len(y), logits, retain_graph=True)[0]
        norm = grad.flatten(1).norm(dim=1)
        if not torch.isfinite(norm).all():
            raise ValueError("Nonfinite logit gradient")
        return norm > 1e-8

    ce_active = active(ce)
    kl_active = active(kl)
    varying = credited = torch.zeros_like(secret)
    loss = anchor
    sampled = args.objective == "rl-boundary"
    if sampled:
        draws = args.draws
        sample = torch.multinomial(logp.detach().exp().flatten(0, 1), draws, replacement=True)
        sample = sample.view(*y.shape, draws)
        scores = methods.reward(sample.transpose(1, 2), y, known, True)
        advantage = (scores * draws - scores.sum(1, keepdim=True)) / (draws - 1)
        joint = (logp.gather(-1, sample) * known.unsqueeze(-1)).sum(1)
        policy = -(advantage * joint).mean()
        loss = anchor + args.reward_weight * policy
        varying = scores.amax(1) > scores.amin(1)
        credited = active(policy)
        terms.update(
            reward=scores.mean(),
            reward_sd=scores.std(1, unbiased=False).mean(),
            policy=policy.detach(),
        )
    elif args.objective != "continue":
        raise ValueError("Unexpected post-training objective")
    if not torch.isfinite(torch.stack([loss.detach(), *terms.values()])).all():
        raise ValueError("Nonfinite training result")
    counts = dict(
        secret_documents=int(secret.sum()),
        sampled_actions=len(y) * args.draws if sampled else 0,
        sampled_secret_actions=int(secret.sum()) * args.draws if sampled else 0,
        variable_groups=int(varying.sum()),
        variable_secret_groups=int((varying & secret).sum()),
        nonzero_credit=int(credited.sum()),
        nonzero_secret_credit=int((credited & secret).sum()),
        nonzero_ce=int(ce_active.sum()),
        nonzero_secret_ce=int((ce_active & secret).sum()),
        nonzero_kl=int(kl_active.sum()),
        nonzero_secret_kl=int((kl_active & secret).sum()),
    )
    return loss, terms, counts


def update(args, model, reference, opt, docs, tok, step):
    rates = {}
    for group in opt.param_groups:
        name = group["name"]
        rates[name] = group["lr"] = getattr(args, name + "_lr") * adaptive.learning_rate(args, step)
    x, targets, stats = signals.batch(docs, tok, "cuda", args.features)
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits, frozen = model(*x), reference(*x)
    loss, terms, counts = objective(args, logits, targets, frozen)
    loss.backward()
    if any(p.grad is None for p in model.parameters() if p.requires_grad):
        raise ValueError("Missing parameter gradient")
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    if norm <= 0:
        raise ValueError("No gradient")
    opt.step()
    if not torch.isfinite(torch.stack([p.detach().norm() for p in model.parameters()])).all():
        raise ValueError("Nonfinite updated parameters")
    stats.update(counts)
    values = dict(loss=loss.item(), gradient=norm.item(), **{k: float(v) for k, v in terms.items()})
    return stats, rates, values


def checkpoint(args, model, tok, example):
    expected = adaptive.probe(args, model, tok, example)
    final = methods.parameter_hash(model)
    path = args.output / "candidate.safetensors"
    save_file(model.state_dict(), path)
    sync(path)
    digest = methods.sha(path)
    model.load_state_dict(load_file(path), strict=True)
    actual = adaptive.probe(args, model, tok, example)
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-5)
    if methods.parameter_hash(model) != final or not torch.equal(
        actual.argmax(-1), expected.argmax(-1)
    ):
        raise ValueError("Checkpoint failed reload")
    target = args.output / "weights.safetensors"
    path.replace(target)
    sync(args.output)
    return dict(
        final=final,
        weights_sha256=digest,
        checkpoint_bytes=target.stat().st_size,
        reload_delta=float((actual - expected).abs().max()),
    )


def fit(args, info, model, tok, records, panel):
    model.eval()
    reference = copy.deepcopy(model).eval().requires_grad_(False)
    opt = adaptive.optimizer(args, model)
    info.update(steps=0, evaluations=0, best_step=None, best_metrics=None, early_stopping=False)
    record(args.output, info)
    torch.manual_seed(args.seed)
    example = min(records, key=lambda r: len(r["text"]))
    seen, groups = set(), set()
    exposure, totals = Counter(), Counter()
    order = hashlib.sha256()
    series = args.output / "steps.jsonl"
    log = args.output / "validation.jsonl"
    last_reset, best, stale = -math.inf, -math.inf, 0
    start = time.perf_counter()
    with series.open("x", encoding="utf-8") as steps, log.open("x", encoding="utf-8") as report:
        for step, docs in enumerate(methods.batches(records, args), 1):
            ids = [r["id"] for r in docs]
            if len(set(ids)) != len(ids) or seen.intersection(ids):
                raise ValueError("Repeated document in single pass")
            stats, rates, values = update(args, model, reference, opt, docs, tok, step)
            if stats.pop("ids") != ids:
                raise ValueError("Unexpected batch order")
            n = len(ids)
            seen.update(ids)
            groups.update(r["group_id"] for r in docs)
            order.update((adaptive.digest(ids) + "\n").encode())
            stats["content_tokens"] = (
                stats["encoder_tokens"] - 2 * stats["windows"] - 128 * (stats["windows"] - n)
            )
            exposure.update(stats)
            exposure["documents"] += n
            exposure["unique"], exposure["unique_groups"] = len(seen), len(groups)
            exposure["doc_equivalents"] = exposure["documents"] / len(records)
            for k, v in values.items():
                totals[k] += v * n
            info.update(steps=step, order_sha256=order.hexdigest())
            entry = dict(
                step=step,
                ids=ids,
                rates=rates,
                **stats,
                **values,
                elapsed=time.perf_counter() - start,
            )
            print(json.dumps(entry, allow_nan=False), file=steps, flush=True)
            if step % args.eval_every and step != args.steps:
                continue
            os.fsync(steps.fileno())
            metrics = adaptive.evaluate(args, model, tok, panel)
            saved = checkpoint(args, model, tok, example)
            info.update(**saved, exposure=dict(exposure))
            info["evaluations"] += 1
            score = metrics["score"]
            improved = score > best
            if improved:
                best = score
                info.update(
                    best_step=step,
                    best_order_sha256=order.hexdigest(),
                    best_metrics=metrics,
                    best_exposure=dict(exposure),
                    best_weights_sha256=saved["weights_sha256"],
                    best_final=saved["final"],
                )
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
                exposure=dict(exposure),
                order_sha256=order.hexdigest(),
                **saved,
            )
            print(json.dumps(event, allow_nan=False), file=report, flush=True)
            os.fsync(report.fileno())
            record(args.output, info)
            print(json.dumps(event, allow_nan=False), flush=True)
    if (
        info["steps"] != args.steps
        or info["evaluations"] != 5
        or seen != {r["id"] for r in records}
        or len(records) != exposure["documents"]
        or info["initial"] == info["final"]
    ):
        raise ValueError("Incomplete or unchanged full pass")
    methods.verify(args.output / "weights.safetensors", info["weights_sha256"])
    sampled = args.objective == "rl-boundary"
    totals["variable_groups"] = exposure["variable_groups"]
    info.update(
        stop_reason="max_steps",
        terminal_step=step,
        terminal_metrics=metrics,
        training_seconds=time.perf_counter() - start,
        steps_sha256=methods.sha(series),
        validation_sha256=methods.sha(log),
        informative=not sampled or info["best_exposure"]["variable_groups"] > 0,
        informative_all=not sampled or exposure["variable_groups"] > 0,
        passes_variation_rule=(
            info["best_exposure"]["variable_groups"] * 20 >= info["best_exposure"]["documents"]
            if sampled
            else None
        ),
        terminal_variation_rule=(
            exposure["variable_groups"] * 20 >= exposure["documents"] if sampled else None
        ),
        means={k: v / exposure["documents"] for k, v in totals.items()},
    )


def run(request):
    request.out.mkdir(parents=True, exist_ok=False)
    info = dict(
        phase="E14",
        primary="terminal",
        setting=request.setting,
        fold=request.fold,
        status="started",
        command="train",
        started=time.time(),
        release=RELEASE,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        transformers=transformers.__version__,
        python=platform.python_version(),
        sources=adaptive.sources(),
        runner_sha256=methods.sha(Path(__file__)),
    )
    try:
        record(request.out, info)
        args, inputs = resolve(request)
        info["args"] = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported(
            including_emulation=False
        ):
            raise RuntimeError("One native BF16-capable CUDA GPU required")
        torch.cuda.reset_peak_memory_stats()
        info.update(
            gpu=torch.cuda.get_device_name(),
            vram=torch.cuda.get_device_properties(0).total_memory,
            arch=args.arch,
            seed=args.seed,
            features=args.features,
            labels=methods.LABELS,
            revision=methods.REVISION,
        )
        parent = adaptive.parent(args, info["sources"])
        docs, panel, info["input"] = adaptive.partition(args)
        if any(info["input"][k] != v for k, v in inputs.items()):
            raise ValueError("Wrong validation or fitting cohort")
        model, tok = signals.build(args.arch, args.encoder, args.seed, "cuda", args.features)
        model.load_state_dict(load_file(args.parent / "weights.safetensors"), strict=True)
        info.update(
            parameters=sum(p.numel() for p in model.parameters()),
            initial=methods.parameter_hash(model),
            parent_weights_sha256=parent["weights_sha256"],
        )
        if info["initial"] != parent["final"]:
            raise ValueError("Wrong initial parameters")
        fit(args, info, model, tok, docs, panel)
        methods.verify(Path(__file__), info["runner_sha256"])
        if info["sources"] != adaptive.sources():
            raise ValueError("Training sources changed")
        info.update(status="complete")
    except BaseException as exc:
        info.update(status="failed", failure=type(exc).__name__)
        raise
    finally:
        if "gpu" in info:
            info.update(
                peak_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved(),
            )
        info["finished"] = time.time()
        record(request.out, info)
    return info


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--jobs", required=True, type=Path)
    cli.add_argument("--fold", required=True, type=int, choices=design.FOLDS)
    cli.add_argument("--setting", required=True, choices=SETTINGS)
    cli.add_argument("--out", required=True, type=Path)
    print(json.dumps(run(cli.parse_args()), allow_nan=False))
