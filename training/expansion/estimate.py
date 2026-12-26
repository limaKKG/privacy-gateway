import argparse
import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path
from statistics import mean, median
from types import SimpleNamespace

import torch
from safetensors.torch import load_file

if __package__:
    from . import adaptive, campaign, credit, methods, risks, signals
else:
    import adaptive
    import campaign
    import credit
    import methods
    import risks
    import signals

ROOT = Path(__file__).resolve().parent
RELEASE = "6d6858602f2cc86bfc14a196791657f691631bc1fa9b19caa2439d626fa3392d"
VARIANTS = ("R04", "conditional", "integrated")
BATCHES, REPEATS, DRAWS, SEED = 256, 8, 4, 42
LIMIT = 20 * 1024**3


def residual(logits, y, known, variant, generator):
    logp = logits.float().log_softmax(-1)
    sample = torch.multinomial(
        logp.detach().exp().flatten(0, 1), DRAWS, replacement=True, generator=generator
    ).view(*y.shape, DRAWS)
    actions = sample.transpose(1, 2)
    scores = risks._span_residual(actions, y, known)
    if variant == "R04":
        advantage = (scores * DRAWS - scores.sum(1, keepdim=True)) / (DRAWS - 1)
        joint = (logp.gather(-1, sample) * known.unsqueeze(-1)).sum(1)
        term = (advantage * joint).mean(1)
    else:
        term = credit.span_term(logp, y, known, actions, variant == "integrated")
    grad = torch.autograd.grad(term.sum(), logits)[0]
    return grad, actions, scores


def norm2(values):
    result = torch.stack(torch._foreach_norm(values)).double().square().sum().item()
    if not math.isfinite(result):
        raise ValueError("Nonfinite parameter gradient")
    return result


@torch.no_grad()
def moment(state, gradients, n):
    if any(g is None for g in gradients):
        raise ValueError("Missing parameter gradient")
    value = math.sqrt(norm2(gradients))
    if n == 1:
        state.update(avg=[g.clone() for g in gradients], m2=0.0, norms=[])
    else:
        delta = torch._foreach_sub(gradients, state["avg"])
        state["m2"] += norm2(delta) * ((n - 1) / n)
        torch._foreach_add_(state["avg"], delta, alpha=1 / n)
    state["norms"].append(value)


def measure(model, inputs, y, known, variant, generator):
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(*inputs)
    grad, actions, scores = residual(logits, y, known, variant, generator)
    logits.backward(grad / len(y))
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    norms = grad.flatten(1).norm(dim=1)
    if (
        logits.shape != (*y.shape, 21)
        or not torch.isfinite(logits).all()
        or not torch.isfinite(scores).all()
        or not torch.isfinite(norms).all()
        or (grad[~known] != 0).any()
    ):
        raise ValueError("Invalid residual gradient")
    return actions, scores, norms, elapsed


def add_counts(counters, strata, scores, norms):
    tied = scores.amax(1) == scores.amin(1)
    active = norms > 1e-8
    for name, mask in strata.items():
        counters.setdefault(name, Counter()).update(
            documents=int(mask.sum()),
            tied=int((tied & mask).sum()),
            nonzero=int(((norms > 0) & mask).sum()),
            active=int((active & mask).sum()),
            tied_and_active=int((active & tied & mask).sum()),
        )


def profile(model, tok, docs, generators, step, repeats):
    x, (y, known, partial), stats = signals.batch(docs, tok, "cuda", False)
    if partial.any() or stats.pop("ids") != [r["id"] for r in docs]:
        raise ValueError("Mismatched batch")
    secret = ((y == 1) | (y == 2)).any(1)
    strata = dict(secret=secret, nonsecret=~secret, clean=(y == 0).all(1))
    states = {v: dict(times=[], strata={}) for v in VARIANTS}
    for i in range(repeats):
        start = ((step - 1) * repeats + i) % len(VARIANTS)
        paired = None
        for variant in VARIANTS[start:] + VARIANTS[:start]:
            actions, scores, norms, elapsed = measure(
                model, x, y, known, variant, generators[variant]
            )
            if paired is None:
                paired = actions
            elif not torch.equal(actions, paired):
                raise ValueError("Different draws across paired estimators")
            state = states[variant]
            state["times"].append(elapsed)
            add_counts(state["strata"], strata, scores, norms)
            moment(state, [p.grad for p in model.parameters() if p.requires_grad], i + 1)
            model.zero_grad(set_to_none=True)
    results = {}
    for variant, state in states.items():
        seconds = mean(state["times"])
        trace = state["m2"] / (repeats - 1) if repeats > 1 else None
        results[variant] = dict(
            seconds=seconds,
            durations=state["times"],
            trace=trace,
            trace_seconds=trace * seconds if trace is not None else None,
            gradient_norms=state["norms"],
            strata=state["strata"],
        )
    return dict(
        batch=step,
        documents=len(docs),
        repeats=repeats,
        sampled_actions=len(docs) * DRAWS * repeats,
        variants=results,
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        **stats,
    )


def summarize(rows):
    results = {}
    for variant in VARIANTS:
        values = [row["variants"][variant] for row in rows]
        totals = {}
        for v in values:
            for name, counts in v["strata"].items():
                totals.setdefault(name, Counter()).update(counts)
        results[variant] = dict(
            median_trace=median(v["trace"] for v in values),
            median_seconds=median(v["seconds"] for v in values),
            median_trace_seconds=median(v["trace_seconds"] for v in values),
            synchronized_seconds=sum(sum(v["durations"]) for v in values),
            zero_trace_batches=sum(v["trace"] == 0 for v in values),
            strata=totals,
        )
    for result in results.values():
        result["beats_R04"] = (
            result["median_trace_seconds"] < results["R04"]["median_trace_seconds"]
        )
    return results


def streams():
    return {v: torch.Generator(device="cuda").manual_seed(SEED) for v in VARIANTS}


def run(args, info):
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported(
        including_emulation=False
    ):
        raise RuntimeError("One native BF16 CUDA GPU required")
    torch.cuda.reset_peak_memory_stats()
    job = args.jobs / f"compare-S01-f{args.fold}"
    seal = campaign.load(job / "verified.json")
    if seal["release"] != RELEASE or seal["temporary"] is not False:
        raise ValueError("Wrong S01 seal")
    trial = job / f"trial-{seal['attempt']}"
    config = SimpleNamespace(
        input=ROOT / "train.jsonl",
        sha256=campaign.TRAIN,
        fold=args.fold,
        mix="complete",
        eval_limit=None,
        seed=SEED,
        steps=BATCHES,
        batch=4,
        command="train",
        arch="encoder",
        features=False,
        parent=trial,
        parent_sha256=seal["receipt_sha256"],
    )
    source = adaptive.sources()
    parent = adaptive.parent(config, source)
    fit, _, cohort = adaptive.partition(config)
    if (
        parent["args"]["objective"] != "ce"
        or parent["args"]["mix"] != "complete"
        or parent["input"]["fit_id_sha256"] != cohort["fit_id_sha256"]
        or parent["labels"] != list(methods.LABELS)
        or not 0 <= parent["reload_delta"] <= 1e-5
        or len(fit) != (30574, 30548, 30546)[args.fold]
    ):
        raise ValueError("Wrong supervised parent or cohort")
    info.update(
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        parent_receipt_sha256=config.parent_sha256,
        parent_weights_sha256=parent["weights_sha256"],
        parent_parameter_sha256=parent["final"],
        train_sha256=campaign.TRAIN,
        sources=source,
        estimate_sha256=methods.sha(Path(__file__)),
        credit_sha256=methods.sha(Path(credit.__file__)),
    )
    model, tok = signals.build("encoder", ROOT / "encoder", SEED, "cuda", False)
    weights = trial / "weights.safetensors"
    model.load_state_dict(load_file(weights), strict=True)
    model.eval()
    if methods.parameter_hash(model) != parent["final"]:
        raise ValueError("Failed parent reload")
    longest = max(fit, key=lambda r: len(r["text"]))
    baseline = adaptive.probe(config, model, tok, longest)
    info["longest"] = profile(model, tok, [longest], streams(), 0, 1)
    methods.dump(args.out / "progress.json", info)
    order = hashlib.sha256()
    rows = []
    rng = streams()
    series = args.out / "batches.jsonl"
    with series.open("x") as log:
        for i, docs in enumerate(methods.batches(fit, config), 1):
            order.update((adaptive.digest([r["id"] for r in docs]) + "\n").encode())
            row = profile(model, tok, docs, rng, i, REPEATS)
            row["elapsed_seconds"] = time.time() - info["started"]
            rows.append(row)
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            print(i, row["elapsed_seconds"], row["peak_reserved_bytes"], flush=True)
    if len(rows) != BATCHES or methods.parameter_hash(model) != parent["final"]:
        raise ValueError("Wrong batch count or changed parent")
    methods.verify(weights, parent["weights_sha256"])
    model.load_state_dict(load_file(weights), strict=True)
    actual = adaptive.probe(config, model, tok, longest)
    torch.testing.assert_close(actual, baseline, atol=1e-5, rtol=0)
    if (
        not torch.equal(actual.argmax(-1), baseline.argmax(-1))
        or methods.parameter_hash(model) != parent["final"]
        or adaptive.sources() != source
    ):
        raise ValueError("Parent or source verification failed")
    info.update(
        status="complete",
        batches=BATCHES,
        documents=BATCHES * config.batch,
        backward_passes=BATCHES * REPEATS * len(VARIANTS),
        sampled_actions=sum(r["sampled_actions"] for r in rows),
        order_sha256=order.hexdigest(),
        batches_sha256=methods.sha(series),
        reload_delta=float((actual - baseline).abs().max()),
        variants=summarize(rows),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        under_memory_limit=torch.cuda.max_memory_reserved() < LIMIT,
        elapsed_seconds=time.time() - info["started"],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--jobs", required=True, type=Path)
    cli.add_argument("--fold", required=True, type=int, choices=range(3))
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    info = dict(
        experiment="E13",
        fold=args.fold,
        started=time.time(),
        status="started",
        seed=SEED,
        repeats=REPEATS,
        draws=DRAWS,
        optimizer_steps=0,
    )
    methods.dump(args.out / "progress.json", info)
    try:
        run(args, info)
    except Exception as exc:
        info.update(
            status="failed",
            failure=type(exc).__name__,
            elapsed_seconds=time.time() - info["started"],
        )
        methods.dump(args.out / "failure.json", info)
        raise
    methods.dump(args.out / "summary.json", info)
