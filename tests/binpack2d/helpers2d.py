"""Test-only helpers: a fixed generator and two valid-action policies."""

import torch
from jaxtyping import Bool, Int64
from torch import Tensor

from binpack2d.env.environment import Observation


class FixedGenerator:
    """An item generator that always returns the same items, ignoring the rng."""

    def __init__(self, items: list[tuple[int, int]]) -> None:
        self.items = items

    def max_items(self, height: int, width: int) -> int:
        return len(self.items)

    def sample(
        self, height: int, width: int, rng: torch.Generator
    ) -> Int64[Tensor, "n 2"]:
        return torch.tensor(self.items, dtype=torch.int64).view(-1, 2)


def random_valid_actions(
    mask: Bool[Tensor, "B m H W"], rng: torch.Generator
) -> Int64[Tensor, "B 3"]:
    """One uniformly random valid (item_index, row, col) per bin.

    Bins with no valid placement get (0, 0, 0); the environment ignores them
    because they are done. Sampling runs on CPU with the CPU ``rng``; the result
    is returned on ``mask.device``.
    """
    H, W = mask.shape[2:]
    flat = mask.flatten(start_dim=1).cpu()
    has_valid = flat.any(dim=1)
    weights = torch.where(
        has_valid[:, None], flat.float(), torch.ones_like(flat, dtype=torch.float)
    )
    index = torch.multinomial(weights, 1, generator=rng).squeeze(1)
    actions = torch.stack([index // (H * W), (index % (H * W)) // W, index % W], dim=1)
    actions[~has_valid] = 0
    return actions.to(mask.device)


def first_valid_actions(obs: Observation) -> torch.Tensor:
    """A deterministic policy: each bin's first valid placement in mask order."""
    H, W = obs.mask.shape[2:]
    index = obs.mask.flatten(start_dim=1).int().argmax(dim=1)
    return torch.stack([index // (H * W), (index % (H * W)) // W, index % W], dim=1)
