"""Distill one-step teacher scores into a distribution over feasible actions."""

import torch
from jaxtyping import Bool, Float32
from torch import Tensor

TIE_TOLERANCE = 1e-6
"""Two teacher Q_1 scores within this gap count as tied."""


def distillation_kl_loss(
    logits: Float32[Tensor, "B C"],
    scores: Float32[Tensor, "B C"],
    valid: Bool[Tensor, "B C"],
    temperature: float,
) -> Float32[Tensor, ""]:
    """Mean KL divergence ``KL(p_beta || pi_phi)`` over valid actions.

    When ``temperature > 0``, ``p_beta = softmax(scores / temperature)`` over
    valid actions. When ``temperature == 0``, ``p_0`` splits probability
    mass uniformly across all actions tied for the maximum ``scores`` entry
    (tie-safe hard cross-entropy).

    Raises:
        ValueError: if ``temperature < 0`` or a state has no valid action.
    """
    if temperature < 0.0:
        raise ValueError(f"temperature must be non-negative, got {temperature}")
    if not valid.any(dim=-1).all():
        raise ValueError("every state must have at least one valid action")

    masked_logits: Float32[Tensor, "B C"] = logits.masked_fill(~valid, -torch.inf)
    masked_scores: Float32[Tensor, "B C"] = scores.masked_fill(~valid, -torch.inf)

    if temperature > 0.0:
        scaled: Float32[Tensor, "B C"] = masked_scores / temperature
        target: Float32[Tensor, "B C"] = torch.softmax(scaled, dim=-1)
        log_target: Float32[Tensor, "B C"] = torch.log_softmax(scaled, dim=-1)
    else:
        best: Float32[Tensor, "B 1"] = masked_scores.max(dim=-1, keepdim=True).values
        is_best: Bool[Tensor, "B C"] = valid & (masked_scores >= best - TIE_TOLERANCE)
        target = is_best.float() / is_best.sum(dim=-1, keepdim=True).float()
        log_target = torch.where(
            is_best, torch.log(target.clamp_min(1e-30)), torch.zeros_like(target)
        )

    log_probs: Float32[Tensor, "B C"] = torch.log_softmax(masked_logits, dim=-1)
    # Use torch.where so padded entries (target == 0, log_probs == -inf) never
    # evaluate 0 * (-inf) = NaN.
    terms: Float32[Tensor, "B C"] = torch.where(
        target > 0, target * (log_target - log_probs), torch.zeros_like(log_probs)
    )
    return terms.sum(dim=-1).mean()
