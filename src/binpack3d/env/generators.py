"""Item generators: each one produces the item sequence for one bin episode."""

import math
from typing import Protocol, runtime_checkable

import torch
from jaxtyping import Float32
from torch import Tensor


# runtime_checkable lets the shape checker used in tests verify a generator
# argument structurally (it has the method).
@runtime_checkable
class ItemGenerator(Protocol):
    """What the environment needs from an item generator."""

    def sample(
        self, num_items: int, rng: torch.Generator
    ) -> Float32[Tensor, "num_items 3"]:
        """One sequence of ``num_items`` items as ``(dx, dy, dz)`` in metres, on CPU.

        All randomness must come from ``rng``.
        """
        ...


class UniformGenerator:
    """Item sides drawn independently and uniformly from ``min_size .. max_size``.

    The same range, in metres, is used for all three sides.
    """

    def __init__(self, min_size: float, max_size: float) -> None:
        if min_size <= 0:
            raise ValueError(f"min_size must be positive, got {min_size}")
        if max_size < min_size:
            raise ValueError(
                f"max_size ({max_size}) must be at least min_size ({min_size})"
            )
        self.min_size = min_size
        self.max_size = max_size

    def sample(
        self, num_items: int, rng: torch.Generator
    ) -> Float32[Tensor, "num_items 3"]:
        unit = torch.rand(num_items, 3, generator=rng)  # uniform in [0, 1)
        return self.min_size + (self.max_size - self.min_size) * unit


class AspectRatioGenerator:
    """Volume-preserving power transform of a base generator's aspect ratios.

    For each item ``s = (dx, dy, dz)`` with geometric mean
    ``g = (dx * dy * dz)^(1/3)``, returns ``g * (s / g)^beta``.
    ``beta = 0`` yields cubes, ``beta = 1`` leaves ``base`` unchanged, and
    ``beta > 1`` amplifies elongation while keeping volume fixed.
    """

    def __init__(self, base: ItemGenerator, beta: float) -> None:
        if not math.isfinite(beta) or beta < 0.0:
            raise ValueError(f"beta must be finite and nonnegative, got {beta}")
        self.base = base
        self.beta = beta

    def sample(
        self, num_items: int, rng: torch.Generator
    ) -> Float32[Tensor, "num_items 3"]:
        sizes = self.base.sample(num_items, rng)
        if self.beta == 1.0:
            return sizes
        sizes64 = sizes.to(torch.float64)
        geo = sizes64.prod(dim=1, keepdim=True).pow(1.0 / 3.0)
        transformed = geo * (sizes64 / geo).pow(self.beta)
        return transformed.to(torch.float32)


class ConstantGenerator:
    """Every item has the same fixed sides ``(dx, dy, dz)`` in metres.

    Used for certainty-equivalence rollouts, where unknown future arrivals are
    replaced by their expected sides.
    """

    def __init__(self, item_size: tuple[float, float, float]) -> None:
        if len(item_size) != 3 or any(side <= 0 for side in item_size):
            raise ValueError(
                f"item_size must have three positive sides, got {item_size}"
            )
        self.item_size = item_size

    def sample(
        self, num_items: int, rng: torch.Generator
    ) -> Float32[Tensor, "num_items 3"]:
        del rng  # no randomness
        return (
            torch.tensor(self.item_size, dtype=torch.float32)
            .expand(num_items, 3)
            .clone()
        )
