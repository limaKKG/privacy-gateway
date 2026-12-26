"""Preference losses on completion log probabilities. Only policy inputs receive gradients."""

import torch
from torch.nn import functional as F


def dpo(chosen, rejected, ref_chosen, ref_rejected, beta=0.1):
    """Mean DPO loss for aligned vectors of summed completion log probabilities."""
    if (
        chosen.ndim != 1
        or not chosen.numel()
        or any(x.shape != chosen.shape for x in (rejected, ref_chosen, ref_rejected))
    ):
        raise ValueError("DPO requires matching nonempty vectors")
    if beta <= 0:
        raise ValueError("DPO beta must be positive")
    policy_gap = chosen.float() - rejected.float()
    reference_gap = ref_chosen.detach().float() - ref_rejected.detach().float()
    return -F.logsigmoid(beta * (policy_gap - reference_gap)).mean()


def grpo(current, old, reference, mask, rewards, beta=0.04):
    """One prompt group, PPO clip 0.2, population reward std, equal completion weights."""
    if (
        current.ndim != 2
        or current.size(0) < 2
        or any(x.shape != current.shape for x in (old, reference, mask))
    ):
        raise ValueError("GRPO needs matching [group, tokens] tensors and at least two samples")
    if rewards.shape != current.shape[:1] or beta < 0:
        raise ValueError("Expected one reward per completion and nonnegative beta")
    active = mask.bool()
    lengths = active.sum(dim=1)
    if (lengths == 0).any():
        raise ValueError("Every completion must have at least one active token")

    scores = rewards.detach().float()
    advantages = (scores - scores.mean()) / (scores.std(unbiased=False) + 1e-4)
    advantages = advantages[:, None]
    # Remove padding before exponentiating, including any -inf sentinel values.
    policy = current.float().masked_fill(~active, 0)
    ratio = (policy - old.detach().float().masked_fill(~active, 0)).exp()
    surrogate = torch.minimum(ratio * advantages, ratio.clamp(0.8, 1.2) * advantages)
    delta = reference.detach().float().masked_fill(~active, 0) - policy
    kl = torch.expm1(delta) - delta
    loss = (beta * kl - surrogate).masked_fill(~active, 0)
    return (loss.sum(dim=1) / lengths).mean()
