import argparse
import itertools
import json
from pathlib import Path
from statistics import median

import torch

if __package__:
    from . import methods
else:
    import methods

CASES = {
    "clean": [0, 0, 0],
    "one": [0, 1, 0],
    "whole": [1, 2, 2],
    "adjacent": [1, 1, 0],
    "distinct": [1, 0, 1],
    "other": [0, 3, 4],
    "mixed": [1, 2, 3],
}
POLICIES = {
    "uniform": (None, 0.2),
    "mostly_outside": (0, 0.9),
    "mostly_start": (1, 0.9),
    "mostly_inside": (2, 0.9),
    "moderate": ("gold", 0.55),
    "confident": ("gold", 0.95),
}
DRAWS = (2, 4, 8)


def trace(r, s, p):
    h = (r[:, None] - r[None, :]).unsqueeze(-1) * (s[:, None] - s[None, :]) * 0.5
    cond = (p[None, :, None] * h).sum(1)
    g = (p[:, None] * cond).sum(0)
    torch.testing.assert_close(g, ((r * p)[:, None] * s).sum(0), rtol=0, atol=1e-12)
    z1 = (p * (cond - g).square().sum(-1)).sum()
    z2 = (p[:, None] * p[None, :] * (h - g).square().sum(-1)).sum()
    return [float((2 * z2 + 4 * (n - 2) * z1) / (n * (n - 1))) for n in DRAWS]


def trial(y, actions, center, mass):
    classes = torch.full_like(y, center) if isinstance(center, int) else y
    probs = torch.full((len(y), 5), (1 - mass) / 4, dtype=torch.float64)
    probs.scatter_(1, classes[:, None], mass)
    p = probs[torch.arange(len(y)), actions].prod(1)
    scores = (torch.nn.functional.one_hot(actions, 5) - probs).flatten(1)
    valid = torch.ones_like(y[None], dtype=torch.bool)
    coverage = methods.reward(actions[None], y[None], valid, False)[0].double()
    whole = methods.reward(actions[None], y[None], valid, True)[0].double()
    residual = whole - 0.5 * coverage
    logcov = probs.log().requires_grad_()
    expected = methods.expected_coverage(logcov.log_softmax(-1)[None], y[None], valid)[0]
    analytic = torch.autograd.grad(expected, logcov)[0].flatten()
    difference = (0.5 * analytic - ((p * (whole - residual))[:, None] * scores).sum(0)).abs().max()
    if float(difference) > 1e-7:
        raise ValueError("Gradient mismatch")
    control = trace(whole, scores, p)
    hybrid = trace(residual, scores, p)
    return dict(
        control=control,
        hybrid=hybrid,
        ratios=[b / a for a, b in zip(control, hybrid, strict=True)],
        max_gradient_gap=float(difference),
    )


def diagnostic():
    torch.set_num_threads(1)
    actions = torch.tensor(list(itertools.product(range(5), repeat=3)))
    rows = []
    for case, y in CASES.items():
        for policy, (center, mass) in POLICIES.items():
            rows.append(
                dict(case=case, policy=policy, **trial(torch.tensor(y), actions, center, mass))
            )
    metrics = {}
    for i, k in enumerate(DRAWS):
        ratios = [r["ratios"][i] for r in rows]
        metrics[str(k)] = dict(
            lower=sum(x < 1 - 1e-6 for x in ratios),
            higher=sum(x > 1 + 1e-6 for x in ratios),
            median=median(ratios),
            minimum=min(ratios),
            maximum=max(ratios),
        )
    return dict(
        policy_points=len(rows),
        actions_per_point=len(actions),
        draws=DRAWS,
        metrics=metrics,
        max_gradient_gap=max(r["max_gradient_gap"] for r in rows),
        rows=rows,
        runner_sha256=methods.sha(Path(__file__)),
        methods_sha256=methods.sha(Path(methods.__file__)),
        torch=torch.__version__,
        optimizer_steps=0,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    result = diagnostic()
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print("::orx:: " + json.dumps(dict(phase="variance", m=result["metrics"]["4"])))
