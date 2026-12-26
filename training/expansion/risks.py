import math

import torch
from torch.nn import functional as F

if __package__:
    from . import methods
else:
    import methods


POST = methods.POST + ("rl-hybrid", "expected-span")
ARMS = ("ce", "edge", *POST)


def _validate(
    logits,
    targets,
    arm,
    frozen,
    draws,
    kl_weight,
    reward_weight,
    edge_weight,
    partial_weight,
    secret_weight,
):
    weights = (kl_weight, reward_weight, edge_weight, partial_weight, secret_weight)
    if arm not in ARMS or type(draws) is not int or draws < 2:
        raise ValueError("Unknown arm or invalid number of policy draws")
    if any(type(w) not in (float, int) or not math.isfinite(w) or w < 0 for w in weights):
        raise ValueError("Weights must be finite and nonnegative")
    if edge_weight == 0 or secret_weight == 0:
        raise ValueError("Edge and secret weights must be positive")
    if (
        not isinstance(logits, torch.Tensor)
        or logits.ndim != 3
        or not logits.is_floating_point()
        or min(logits.shape[:2]) < 1
        or logits.shape[2] < 3
        or logits.shape[2] % 2 != 1
        or not isinstance(targets, (tuple, list))
        or len(targets) != 3
        or any(not isinstance(t, torch.Tensor) or t.device != logits.device for t in targets)
    ):
        raise ValueError("Expected BIO logits and aligned target tensors")
    y, known, partial = targets
    if (
        y.shape != logits.shape[:2]
        or y.dtype != torch.long
        or known.shape != y.shape
        or known.dtype != torch.bool
        or partial.shape != (len(y),)
        or partial.dtype != torch.bool
    ):
        raise ValueError("Invalid annotation tensor shape or type")
    valid = (
        torch.isfinite(logits).all()
        & ((y >= 0) & (y < logits.shape[-1])).all()
        & (known | (y == 0)).all()
        & known.any(1).all()
        & (~partial[:, None] | ~known | (y > 0)).all()
        & (partial[:, None] | known[:, :-1] | ~known[:, 1:]).all()
    )
    if arm in POST:
        if (
            not isinstance(frozen, torch.Tensor)
            or not frozen.is_floating_point()
            or frozen.shape != logits.shape
            or frozen.device != logits.device
        ):
            raise ValueError("Post-training requires matching reference logits")
        valid = valid & ~partial.any() & torch.isfinite(frozen).all()
    if not valid:
        raise ValueError("Invalid logits or incomplete supervision for the selected objective")


def _supervised(logp, y, known, partial, edge, edge_weight, partial_weight, secret_weight):
    if (edge_weight, partial_weight, secret_weight) == (3, 0.25, 6):
        return methods.supervised_loss(logp, y, known, partial, edge)
    weight = torch.where((y == 1) | (y == 2), secret_weight, torch.where(y > 0, 3.0, 1.0))
    if edge:
        _, begin, end = methods.boundaries(y)
        focus = begin | end | F.pad(begin[:, 1:], (0, 1)) | F.pad(end[:, :-1], (1, 0))
        weight = torch.where(focus, weight * edge_weight, weight)
    weight = weight * known
    losses = -logp.gather(-1, y.unsqueeze(-1)).squeeze(-1)
    per_doc = (losses * weight).sum(1) / weight.sum(1)
    return (per_doc * torch.where(partial, partial_weight, 1.0)).mean()


def expected_secret_counts(logp, y, known):
    outside = torch.cat((logp[..., :1], logp[..., 3:]), -1).logsumexp(-1)
    secret_mass = torch.logaddexp(logp[..., 1], logp[..., 2])
    other = (-F.softplus(secret_mass - outside)).masked_fill(~known, 0)
    non_inside = torch.logaddexp(outside, logp[..., 1])
    stop = (-F.softplus(logp[..., 2] - non_inside)).masked_fill(~known, 0)
    start = torch.logaddexp(logp[..., 1], logp[..., 2] + F.pad(other[:, :-1], (1, 0))).clamp_max(0)
    count = (start.exp() * known).sum(1)
    category, begin, end = methods.boundaries(y)
    secret = (category == 1) & known
    first = secret & begin
    term = torch.where(first, start, logp[..., 2]).masked_fill(~secret, 0)
    term = term + F.pad(stop[:, 1:], (0, 1)).masked_fill(~(secret & end), 0)
    group = first.long().cumsum(1)
    log_hits = logp.new_zeros((len(y), y.shape[1] + 1)).scatter_add(1, group, term)
    hits = (log_hits.gather(1, group).exp() * first).sum(1)
    return hits, count, first.sum(1), other.sum(1).exp()


def _span_residual(actions, y, known):
    gold, starts, ends = methods.boundaries(y[:, None])
    pred, ps, pe = methods.boundaries(actions.masked_fill(~known[:, None], 0))
    group = starts.long().cumsum(-1).expand_as(pred)
    wrong = (gold > 0) & ((pred != gold) | (ps != starts) | (pe != ends))
    errors = pred.new_zeros((*pred.shape[:-1], pred.shape[-1] + 1))
    errors.scatter_add_(-1, group, wrong.long())
    exact = starts & (errors.gather(-1, group) == 0)

    def f1(g, p):
        total = g.sum(-1) + p.sum(-1)
        return torch.where(total > 0, 2 * (exact & g).sum(-1) / total.clamp_min(1), 1.0)

    return 0.25 * f1(starts, ps) + 0.25 * f1(starts & (gold == 1), ps & (pred == 1))


def objective(
    logits,
    targets,
    arm,
    frozen=None,
    *,
    draws=4,
    kl_weight=0.05,
    reward_weight=0.05,
    edge_weight=3.0,
    partial_weight=0.25,
    secret_weight=6.0,
):
    _validate(
        logits,
        targets,
        arm,
        frozen,
        draws,
        kl_weight,
        reward_weight,
        edge_weight,
        partial_weight,
        secret_weight,
    )
    y, known, partial = targets
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    logp = logits.log_softmax(-1)
    value = _supervised(
        logp, y, known, partial, arm == "edge", edge_weight, partial_weight, secret_weight
    )
    metrics = dict(ce=value.detach())
    if arm in POST:
        reference = frozen.detach().to(logp.dtype).log_softmax(-1)
        kl = (logp.exp() * (logp - reference)).sum(-1)
        kl = ((kl * known).sum(1) / known.sum(1)).mean()
        value = value + kl_weight * kl
        metrics["kl"] = kl.detach()
    if arm in ("expected-coverage", "expected-span", "rl-hybrid"):
        coverage = methods.expected_coverage(logp, y, known).mean()
        if arm == "expected-coverage":
            value = value - reward_weight * coverage
            metrics["expected_reward"] = coverage.detach()
        else:
            value = value - reward_weight * 0.5 * coverage
            metrics["expected_coverage"] = coverage.detach()
    if arm == "expected-span":
        hits, count, gold, empty = expected_secret_counts(logp, y, known)
        score = torch.where(gold > 0, 2 * hits / (gold + count).clamp_min(1), empty).mean()
        value = value - reward_weight * 0.5 * score
        metrics.update(
            expected_secret_hits=hits.detach().mean(),
            expected_secret_count=count.detach().mean(),
            span_surrogate=score.detach(),
            surrogate_reward=0.5 * (score.detach() + metrics["expected_coverage"]),
        )
    if arm.startswith("rl-"):
        sample = torch.multinomial(logp.detach().exp().flatten(0, 1), draws, replacement=True)
        sample = sample.view(*y.shape, draws)
        actions = sample.transpose(1, 2)
        hybrid = arm == "rl-hybrid"
        if hybrid:
            scores = _span_residual(actions, y, known)
        else:
            scores = methods.reward(actions, y, known, arm == "rl-boundary")
        advantage = (scores * draws - scores.sum(1, keepdim=True)) / (draws - 1)
        joint = (logp.gather(-1, sample) * known.unsqueeze(-1)).sum(1)
        pg = -(advantage * joint).mean()
        value = value + reward_weight * pg
        metrics.update(
            reward=scores.mean() + (0.5 * metrics["expected_coverage"] if hybrid else 0),
            reward_sd=scores.std(1, unbiased=False).mean(),
            variable_groups=(scores.amax(1) > scores.amin(1)).sum(),
            policy=pg.detach(),
        )
    if not torch.isfinite(torch.stack([value.detach(), *metrics.values()])).all():
        raise ValueError("Nonfinite objective")
    return value, metrics
