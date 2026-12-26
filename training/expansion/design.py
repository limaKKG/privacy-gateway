import math
from statistics import mean, median

FOLDS = (0, 1, 2)
SEEDS = (42, 43, 44)
PHASES = ("screen", "promote", "compare", "policy", "refit", "replicate")
BATCH = 4
SFT = {
    "H0": (2e-5, 5e-4, 0.01, 0.05, 6),
    "H1": (1e-5, 3e-4, 0.01, 0.05, 6),
    "H2": (3e-5, 7e-4, 0.01, 0.05, 6),
    "H3": (2e-5, 5e-4, 0.05, 0.1, 6),
    "H4": (2e-5, 5e-4, 0.01, 0.05, 3),
    "H5": (2e-5, 5e-4, 0.01, 0.05, 10),
}
SCRATCH = {
    "C0": (0.001, 0.01, 0.05),
    "C1": (0.0005, 0.01, 0.05),
    "C2": (0.002, 0.01, 0.05),
    "C3": (0.001, 0.05, 0.10),
}
POLICY = {
    "P0": (4, 0.05, 0.05),
    "P1": (8, 0.05, 0.05),
    "P2": (4, 0.10, 0.05),
    "P3": (4, 0.05, 0.01),
}
SUPERVISED = {
    "S01": ("encoder", "ce", "complete", False),
    "S02": ("encoder", "edge", "complete", False),
    "S03": ("encoder", "ce", "all", False),
    "S04": ("encoder", "edge", "all", False),
    "S05": ("encoder", "ce", "complete", True),
    "S06": ("encoder", "edge", "all", True),
    "T01": ("scratch", "ce", "complete", False),
    "T02": ("random", "ce", "complete", False),
}
POST = {
    "R00": ("continue", "S01"),
    "R01": ("rl-coverage", "S01"),
    "R02": ("rl-boundary", "S01"),
    "R03": ("expected-coverage", "S01"),
    "R04": ("rl-hybrid", "S01"),
    "R05": ("expected-span", "S01"),
    "R06": ("continue", "S06"),
    "R07": ("rl-hybrid", "S06"),
}
CONTROL = {
    "S01": None,
    "S02": "S01",
    "S03": "S01",
    "S04": "S01",
    "S05": "S01",
    "S06": "S04",
    "T01": "S01",
    "T02": "S01",
    "R00": "S01",
    "R01": "R00",
    "R02": "R00",
    "R03": "R00",
    "R04": "R00",
    "R05": "R00",
    "R06": "S06",
    "R07": "R06",
}


def specification():
    return dict(
        seeds=SEEDS,
        folds=FOLDS,
        phases=PHASES,
        batch=BATCH,
        supervised=SUPERVISED,
        post=POST,
        control=CONTROL,
        encoder_search=SFT,
        scratch_search=SCRATCH,
        policy_search=POLICY,
        jobs=dict(screen=30, promote=12, compare=24, policy=42, refit=16),
    )


def settings(arm, h="H0", c="C0", p="P0"):
    objective, parent = POST.get(arm, (None, None))
    arch, base, mix, features = SUPERVISED[parent or arm]
    encoder, head, decay, warm, secret = SFT[h]
    if arch == "scratch":
        head, decay, warm = SCRATCH[c]
        secret = 6
    draws, reward, kl = POLICY[p]
    return dict(
        arch=arch,
        objective=objective or base,
        mix="complete" if parent else mix,
        features=features,
        encoder_lr=encoder * (0.25 if parent else 1),
        head_lr=head * (0.25 if parent else 1),
        weight_decay=decay,
        warmup_fraction=warm,
        secret_weight=secret,
        edge_weight=3.0,
        partial_weight=0.25,
        draws=draws,
        reward_weight=reward,
        kl_weight=kl,
    )


def horizon(n, post, level):
    epoch = math.ceil(n / BATCH)
    cap = epoch if post else epoch * 3
    if level == "short":
        steps = max(1, math.ceil(epoch / (12 if post else 4)))
        limit = 768
        interval = math.ceil(steps / 3)
    elif level == "medium":
        steps = max(1, math.ceil(epoch / (3 if post else 1)))
        limit = 3072
        interval = math.ceil(steps / 5)
    elif level == "full":
        steps = cap
        limit = None
        interval = math.ceil(epoch / (5 if post else 3))
    else:
        raise ValueError("Unknown rung")
    return dict(
        batch=BATCH,
        steps=steps,
        schedule_steps=cap,
        eval_every=interval,
        eval_limit=limit,
        eval_batch=BATCH,
        patience=3,
        min_delta=0.001,
    )


def summary(receipts):
    if len(receipts) != len(FOLDS) or tuple(r["args"]["fold"] for r in receipts) != FOLDS:
        raise ValueError("Expected three ordered training folds")
    names = ("score", "leak", "exact", "missed", "clean", "excess", "typed")
    if any(
        r["status"] != "complete"
        or r["args"]["seed"] != SEEDS[0]
        or not 1 <= r["best_step"] <= r["steps"] <= r["args"]["steps"]
        or any(not 0 <= r["best_metrics"][k] <= 1 for k in names)
        for r in receipts
    ):
        raise ValueError("Invalid training-fold receipt")
    values = [{k: r["best_metrics"][k] for k in names} for r in receipts]
    return dict(
        eligible=all(r["informative"] is True for r in receipts),
        means={k: mean(v[k] for v in values) for k in names},
        worst_leak=max(v["leak"] for v in values),
        per_fold=values,
        steps=[r["best_step"] for r in receipts],
    )


def rank(results):
    def order(name):
        item = results[name]
        m = item["means"]
        return (
            -m["score"],
            item["worst_leak"],
            m["leak"],
            -m["exact"],
            m["missed"],
            m["clean"],
            m["excess"],
            name,
        )

    return sorted((name for name in results if results[name]["eligible"]), key=order)


def stages(counts, submit, until, replicate=None):
    if until not in PHASES or (until == "replicate") != (replicate is not None):
        raise ValueError("Check phase and replication choice")
    if replicate is not None and replicate not in CONTROL:
        raise ValueError("Unknown replication contrast")
    if set(counts) != set(FOLDS) or any(type(n) is not int or n < 1 for n in counts.values()):
        raise ValueError("Invalid full supervision sizes")
    total = sum(counts.values())
    report = dict(screen={}, promote={}, compare={}, policy={}, selected={}, refit={})
    selected = report["selected"]

    def cv(tag, arm, cfg, level):
        receipts = []
        for fold in FOLDS:
            args = dict(
                **cfg, seed=SEEDS[0], fold=fold, **horizon(total - counts[fold], arm in POST, level)
            )
            parent = f"compare-{POST[arm][1]}-f{fold}" if arm in POST else None
            receipts.append(submit(f"{tag}-f{fold}", args, parent))
        return summary(receipts)

    def trials(group, keys):
        result = {}
        for key in keys:
            arm = {"H": "S01", "C": "T01", "P": "R02"}[key[0]]
            params = {key[0].lower(): key}
            if arm == "R02":
                params["h"] = selected["h"]
            cfg = settings(arm, **params)
            result[key] = cv(f"{group}-{key}", arm, cfg, "short" if group == "screen" else "medium")
        report[group].update(result)
        return rank(result)

    h = trials("screen", SFT)
    c = trials("screen", SCRATCH)
    if until == "screen":
        return report
    selected["h"] = trials("promote", h[:2])[0]
    selected["c"] = trials("promote", c[:2])[0]
    if until == "promote":
        return report
    for arm in SUPERVISED:
        report["compare"][arm] = cv(f"compare-{arm}", arm, settings(arm, **selected), "full")
    if until == "compare":
        return report
    p = trials("screen", POLICY)
    finalists = trials("promote", p[:2])
    selected["p"] = finalists[0] if finalists else "P0"
    report["policy_fallback"] = not finalists
    for arm in POST:
        report["policy"][arm] = cv(f"policy-{arm}", arm, settings(arm, **selected), "full")
    if until == "policy":
        return report

    def duration(arm):
        if arm in POST:
            anchor = "R06" if POST[arm][1] == "S06" else "R00"
            steps = report["policy"][anchor]["steps"]
        else:
            anchor = "T01" if arm == "T01" else "S01"
            steps = report["compare"][anchor]["steps"]
        exposure = median(s / math.ceil((total - counts[f]) / BATCH) for f, s in enumerate(steps))
        return min(
            math.ceil(total / BATCH) * (1 if arm in POST else 3),
            max(1, round(exposure * math.ceil(total / BATCH))),
        )

    def refit(arm, seed):
        name = f"refit-{arm}-s{seed}"
        if name in report["refit"]:
            return name
        parent = refit(POST[arm][1], seed) if arm in POST else None
        cfg = horizon(total, arm in POST, "full")
        cfg["steps"] = duration(arm)
        args = dict(**settings(arm, **selected), seed=seed, fold=-1, **cfg)
        receipt = submit(name, args, parent)
        if receipt["status"] != "complete" or receipt["best_step"] != cfg["steps"]:
            raise ValueError("Incomplete all-training fit")
        cv_result = (report["policy"] if arm in POST else report["compare"])[arm]
        report["refit"][name] = dict(
            steps=cfg["steps"],
            parent=parent,
            eligible=cv_result["eligible"] and receipt["informative"] is True,
        )
        return name

    for arm in CONTROL:
        refit(arm, SEEDS[0])
    if until == "replicate":
        if not report["refit"][f"refit-{replicate}-s42"]["eligible"]:
            raise ValueError("No informative contrast for replication")
        for seed in SEEDS[1:]:
            if CONTROL[replicate]:
                refit(CONTROL[replicate], seed)
            refit(replicate, seed)
    return report
