import argparse
import itertools
import json
from collections import Counter
from pathlib import Path
from statistics import median

import torch
from torch.nn import functional as F

if __package__:
    from . import campaign, methods, risks, variance
else:
    import campaign
    import methods
    import risks
    import variance


def previous(x):
    return F.pad(x[..., :-1], (1, 0))


def following(x):
    return F.pad(x[..., 1:], (0, 1))


@torch.no_grad()
def alternatives(actions, y, known, classes, dtype, integrate_empty=True):
    actions = actions.masked_fill(~known[:, None], 0)
    g, begin, end = methods.boundaries(y[:, None])
    pred, starts, _ = methods.boundaries(actions)
    group = begin.long().cumsum(-1).expand_as(pred)
    left, right = previous(pred), following(actions)
    inner = 2 * g
    good = (actions == inner) & (~begin | (left != g))
    good = good | (begin & (actions == inner - 1))
    own_error = (g > 0) & ~good
    tail_error = end & (right == inner)
    errors = pred.new_zeros((*pred.shape[:-1], pred.shape[-1] + 1))
    errors.scatter_add_(-1, group, own_error.long() + tail_error.long())
    misses = errors.gather(-1, group)
    hit = begin & (misses == 0)
    can_own = (g > 0) & (misses == own_error.long())
    can_end = end & (misses == tail_error.long())
    can_next = begin & (actions == inner) & can_own

    def col(x):
        return x.unsqueeze(-1)

    a = torch.arange(classes, device=actions.device)
    kind = (a + 1) // 2
    new_own = (a == col(inner)) & col(~begin | (left != g))
    new_own = new_own | (col(begin) & (a == col(inner) - 1))
    new_left_end = a != col(previous(inner))
    new_right_begin = kind != col(following(g))

    def difference(allowed, before, after):
        return col(allowed) * (after.to(torch.int8) - col(before).to(torch.int8))

    at = difference(can_own, good, new_own)
    prev = difference(previous(can_end), ~previous(tail_error), new_left_end)
    nxt = difference(following(can_next), following(good), new_right_begin)
    start_here = (kind > 0) & ((a % 2 == 1) | (kind != col(left)))
    start_right = col(right > 0) & (col(right % 2 == 1) | (kind != col(following(pred))))

    def score(secret):
        gold = begin & (g == 1) if secret else begin
        guessed = starts & (pred == 1) if secret else starts
        n = col(gold.sum(-1, keepdim=True))
        hits = col((hit & gold).sum(-1, keepdim=True))
        count = col(guessed.sum(-1, keepdim=True) - guessed.long() - following(guessed).long())
        if secret:
            hits = (
                hits
                + at * col(g == 1)
                + prev * col(previous(g) == 1)
                + nxt * col(following(g) == 1)
            )
            count = count + (start_here & (kind == 1)) + (start_right & col(following(pred) == 1))
        else:
            hits = hits + at + prev + nxt
            count = count + start_here + start_right
        total = n + count
        value = 2 * hits.to(dtype) / total.clamp_min(1)
        if integrate_empty:
            return value
        return torch.where(total == 0, 1.0, value)

    result = 0.25 * (score(False) + score(True))
    return result.masked_fill(~known[:, None, :, None], 0)


def empty_terms(logp, y, known):
    none = (logp[..., 0] * known).sum(-1).exp()
    other = torch.cat((logp[..., :1], logp[..., 3:]), -1).logsumexp(-1)
    nonsecret = (other * known).sum(-1).exp()
    return 0.25 * (none * (y == 0).all(-1) + nonsecret * ~((y == 1) | (y == 2)).any(-1))


def span_term(logp, y, known, actions, integrate_empty=True):
    total = torch.zeros_like(logp)
    for section in actions.split(2, dim=1):
        values = alternatives(section, y, known, logp.shape[-1], logp.dtype, integrate_empty)
        total.add_(values.sum(1))
    total.div_(actions.shape[1])
    centered = total - total[..., :1]
    result = (centered * logp.exp()).sum((1, 2))
    if integrate_empty:
        result = result + empty_terms(logp, y, known)
    return result


def objective(
    logits,
    targets,
    frozen,
    *,
    draws=4,
    kl_weight=0.05,
    reward_weight=0.05,
    edge_weight=3.0,
    partial_weight=0.25,
    secret_weight=6.0,
    integrate_empty=True,
):
    anchor, metrics = risks.objective(
        logits,
        targets,
        "continue",
        frozen,
        draws=draws,
        kl_weight=kl_weight,
        reward_weight=reward_weight,
        edge_weight=edge_weight,
        partial_weight=partial_weight,
        secret_weight=secret_weight,
    )
    y, known, _ = targets
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    logp = logits.log_softmax(-1)
    actions = torch.multinomial(logp.detach().exp().flatten(0, 1), draws, replacement=True)
    actions = actions.view(*y.shape, draws).transpose(1, 2)
    span = span_term(logp, y, known, actions, integrate_empty)
    coverage = methods.expected_coverage(logp, y, known)
    scores = risks._span_residual(actions, y, known)
    reward = 0.5 * coverage + scores.mean(-1)
    loss = anchor - reward_weight * (reward + span - span.detach()).mean()
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite conditional gradient objective")
    metrics.update(
        expected_coverage=coverage.detach().mean(),
        reward=reward.detach().mean(),
        reward_sd=scores.std(1, unbiased=False).mean(),
        variable_groups=(scores.amax(1) > scores.amin(1)).sum(),
    )
    return loss, metrics


def intervals(tags):
    spans = set()
    start = last = 0
    for i, tag in enumerate([*tags, 0]):
        kind = (tag + 1) // 2
        if tag % 2 or kind != last:
            if last:
                spans.add((last, start, i))
            start = i
        last = kind
    return spans


def residual(gold, candidate):
    def f1(g, p):
        return 2 * len(g & p) / (len(g) + len(p)) if g or p else 1.0

    def secrets(s):
        return {x for x in s if x[0] == 1}

    return 0.25 * (f1(gold, candidate) + f1(secrets(gold), secrets(candidate)))


def exact():
    choices = list(itertools.product(range(5), repeat=3))
    actions = torch.tensor(choices)
    rows = []
    for case, labels in variance.CASES.items():
        y = torch.tensor(labels)
        mask = torch.ones_like(y[None], dtype=torch.bool)
        gold = intervals(labels)
        rewards = torch.tensor([residual(gold, intervals(a)) for a in choices], dtype=torch.float64)
        table = alternatives(actions[None], y[None], mask, 5, torch.float64, False)[0]
        for j in range(3):
            for a in range(5):
                new = actions.clone()
                new[:, j] = a
                index = 25 * new[:, 0] + 5 * new[:, 1] + new[:, 2]
                torch.testing.assert_close(table[:, j, a], rewards[index], rtol=0, atol=1e-14)
        empty = alternatives(actions[None], y[None], mask, 5, torch.float64, True)[0]
        for policy, (center, mass) in variance.POLICIES.items():
            focus = torch.full_like(y, center) if isinstance(center, int) else y
            probs = torch.full((3, 5), (1 - mass) / 4, dtype=torch.float64)
            probs.scatter_(1, focus[:, None], mass)
            p = probs[torch.arange(3), actions].prod(1)
            scores = (F.one_hot(actions, 5) - probs).flatten(1)
            truth = ((p * rewards)[:, None] * scores).sum(0)
            baseline = variance.trace(rewards, scores, p)
            report = dict(case=case, policy=policy, r04=baseline)
            for name, q, flag in (
                ("conditional", table, False),
                ("conditional_empty", empty, True),
            ):
                x = probs.log().expand(len(choices), -1, -1).clone().requires_grad_()
                logp = x.log_softmax(-1)
                term = span_term(
                    logp,
                    y[None].expand(len(choices), -1),
                    mask.expand(len(choices), -1),
                    actions[:, None],
                    flag,
                )
                grad = torch.autograd.grad(term.sum(), x)[0].flatten(1)
                mean = (p[:, None] * grad).sum(0)
                error = (mean - truth).abs().max()
                if not torch.isfinite(grad).all() or error > 1e-10:
                    raise ValueError("Unexpected mean gradient")
                centered = q - (probs * q).sum(-1, keepdim=True)
                fluctuation = grad - mean
                single = (centered * probs).flatten(1)
                torch.testing.assert_close(
                    fluctuation, single - (p[:, None] * single).sum(0), rtol=0, atol=1e-12
                )
                trace = float((p * fluctuation.square().sum(-1)).sum())
                relative = [
                    trace / n / base for n, base in zip(variance.DRAWS, baseline, strict=True)
                ]
                report[name] = dict(max_gradient_error=float(error), variance_ratio=relative)
            rows.append(report)
    summary = {}
    for name in ("conditional", "conditional_empty"):
        ratios = [r[name]["variance_ratio"][1] for r in rows]
        summary[name] = dict(
            median_ratio=median(ratios),
            min_ratio=min(ratios),
            max_ratio=max(ratios),
            improvements=sum(v < 1 for v in ratios),
            max_gradient_error=max(r[name]["max_gradient_error"] for r in rows),
        )
    return dict(draws=variance.DRAWS, summary=summary, points=rows)


def stress(path):
    methods.verify(path, campaign.TRAIN)
    with path.open(encoding="utf-8") as file:
        data = [r for r in map(json.loads, file) if r["supervision"] == "complete"]
    if len(data) != 45834 or any(r["split"] != "train" for r in data):
        raise ValueError("Expected complete training rows")
    data.sort(key=lambda r: len(r["text"]), reverse=True)
    torch.manual_seed(42)
    counts = {}
    pos = 0
    classes = 2 * len(methods.LABELS) - 1
    while pos < len(data):
        width = len(data[pos]["text"])
        batch = data[pos : pos + min(128, max(1, 8192 // width))]
        pos += len(batch)
        y = torch.tensor([methods.tags(r) + [0] * (width - len(r["text"])) for r in batch])
        lengths = torch.tensor([len(r["text"]) for r in batch])
        mask = torch.arange(width) < lengths[:, None]
        typ, start, end = methods.boundaries(y)
        edge = start | end
        focus = edge | previous(edge) | following(edge)
        mass = torch.where(focus, 0.96, 0.9999)
        probs = ((1 - mass) / (classes - 1)).unsqueeze(-1).expand(-1, -1, classes).clone()
        probs.scatter_(2, y.unsqueeze(-1), mass.unsqueeze(-1))
        logits = probs.log().requires_grad_()
        logp = logits.log_softmax(-1)
        shape = (len(batch), 4, width)
        wrong = torch.randint(classes - 1, shape)
        wrong = wrong + (wrong >= y[:, None])
        actions = torch.where(torch.rand(shape) < mass[:, None], y[:, None], wrong)
        r = risks._span_residual(actions, y, mask)
        tied = r.amax(1) == r.amin(1)
        term = span_term(logp, y, mask, actions)
        grad = torch.autograd.grad(term.sum(), logits)[0]
        norm = grad.flatten(1).norm(dim=1)
        if not torch.isfinite(norm).all() or (grad[~mask] != 0).any():
            raise ValueError("Invalid stress gradient")
        active = norm > 1e-8
        secret = (typ == 1).any(1)
        clean = (typ == 0).all(1)
        for key, subset in (
            ("all", lengths > 0),
            ("secret", secret),
            ("clean", clean),
            ("other", ~secret & ~clean),
            ("long", lengths > 1024),
            ("multi", ((typ == 1) & start).sum(1) > 1),
        ):
            counts.setdefault(key, Counter()).update(
                documents=int(subset.sum()),
                tied=int((tied & subset).sum()),
                active=int((active & subset).sum()),
                tied_and_active=int((active & tied & subset).sum()),
            )
    return dict(seed=42, draws=4, classes=classes, train_sha256=campaign.TRAIN, subsets=counts)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--train", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(4)
    output = dict(torch=str(torch.__version__), exact=exact())
    if args.train:
        output["stress"] = stress(args.train)
    print(json.dumps(output, indent=2, allow_nan=False))
