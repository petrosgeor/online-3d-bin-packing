"""Test-only helpers for binpack3d: a fixed generator and two valid-action policies."""

import torch
from jaxtyping import Bool, Float32, Int64
from torch import Tensor

from binpack3d.env.environment import Observation


class FixedGenerator:
    """An item generator that returns the listed items in order, ignoring the rng.

    When more items are asked for than are listed, the list repeats from its
    start.
    """

    def __init__(self, items: list[tuple[float, float, float]]) -> None:
        self.items = items
        self.requested: list[int] = []
        """The ``num_items`` of every call, so a test can check what was asked."""

    def sample(
        self, num_items: int, rng: torch.Generator
    ) -> Float32[Tensor, "num_items 3"]:
        self.requested.append(num_items)
        rows = [self.items[index % len(self.items)] for index in range(num_items)]
        return torch.tensor(rows, dtype=torch.float32).view(num_items, 3)


def random_valid_actions(
    valid: Bool[Tensor, "B C"], rng: torch.Generator
) -> Int64[Tensor, " B"]:
    """One uniformly random valid candidate index per bin.

    Bins with no valid candidate get index 0; they are done, so the caller must
    not step them. Sampling runs on CPU with the CPU ``rng``; the result is
    returned on ``valid.device``.
    """
    flat = valid.cpu()
    has_valid = flat.any(dim=1)
    weights = torch.where(
        has_valid[:, None], flat.float(), torch.ones_like(flat, dtype=torch.float)
    )
    index = torch.multinomial(weights, 1, generator=rng).squeeze(1)
    index[~has_valid] = 0
    return index.to(valid.device)


def first_valid_actions(obs: Observation) -> Int64[Tensor, " B"]:
    """A deterministic policy: each bin's valid candidate with the lowest index."""
    return obs.valid.int().argmax(dim=1)
