"""Item generators: each one produces the item sequence for one bin episode."""

from typing import Protocol, runtime_checkable

import torch
from jaxtyping import Int64
from torch import Tensor


# runtime_checkable lets the shape checker used in tests verify a generator
# argument structurally (it has the two methods).
@runtime_checkable
class ItemGenerator(Protocol):
    """What the environment needs from an item generator."""

    def max_items(self, height: int, width: int) -> int:
        """The most items ``sample`` can return for this bin size."""
        ...

    def sample(
        self, height: int, width: int, rng: torch.Generator
    ) -> Int64[Tensor, "n 2"]:
        """One sequence of n <= max_items ``(height, width)`` items, on CPU."""
        ...


class UniformGenerator:
    """Item heights and widths drawn independently and uniformly.

    Both sides are drawn from ``min_size .. max_size``; ``max_size`` defaults to
    half of that bin side (at least 1). A sequence has as many items as could
    possibly fit, ``(H * W) // min_size**2``.
    """

    def __init__(self, min_size: int = 1, max_size: int | None = None) -> None:
        if min_size < 1:
            raise ValueError(f"min_size must be at least 1, got {min_size}")
        if max_size is not None and max_size < min_size:
            raise ValueError(
                f"max_size ({max_size}) must be at least min_size ({min_size})"
            )
        self.min_size = min_size
        self.max_size = max_size

    def max_items(self, height: int, width: int) -> int:
        return (height * width) // (self.min_size * self.min_size)

    def sample(
        self, height: int, width: int, rng: torch.Generator
    ) -> Int64[Tensor, "n 2"]:
        length = self.max_items(height, width)
        sides = []
        for name, bin_side in (("height", height), ("width", width)):
            upper = (
                self.max_size if self.max_size is not None else max(1, bin_side // 2)
            )
            if upper > bin_side:
                raise ValueError(
                    f"max_size {upper} is larger than the bin {name} {bin_side}"
                )
            if upper < self.min_size:
                raise ValueError(
                    f"min_size {self.min_size} is larger than the bin {name} allows"
                )
            sides.append(
                torch.randint(self.min_size, upper + 1, (length,), generator=rng)
            )
        return torch.stack(sides, dim=1)


class CuttingGenerator:
    """Pieces made by cutting the bin into rectangles, then shuffled.

    The pieces tile the bin, so a perfect packing always exists. Each round cuts
    a piece, picked in proportion to its area, all the way across at a random
    position, until there are ``num_items`` pieces or none can be cut. No piece
    is thinner than ``min_side``.
    """

    def __init__(self, num_items: int, min_side: int = 1) -> None:
        if num_items < 1:
            raise ValueError(f"num_items must be at least 1, got {num_items}")
        if min_side < 1:
            raise ValueError(f"min_side must be at least 1, got {min_side}")
        self.num_items = num_items
        self.min_side = min_side

    def max_items(self, height: int, width: int) -> int:
        return self.num_items

    def cut(
        self, height: int, width: int, rng: torch.Generator
    ) -> list[tuple[int, int, int, int]]:
        """The pieces as ``(top, left, h, w)`` in their original tiling positions."""
        pieces = [(0, 0, height, width)]
        while len(pieces) < self.num_items:
            cuttable = [
                index
                for index, (_, _, h, w) in enumerate(pieces)
                if self._can_split(h) or self._can_split(w)
            ]
            if not cuttable:
                break
            areas = torch.tensor([float(pieces[i][2] * pieces[i][3]) for i in cuttable])
            chosen = cuttable[int(torch.multinomial(areas, 1, generator=rng))]
            top, left, h, w = pieces[chosen]

            # "rows" splits the piece's rows (a top part and a bottom part);
            # "cols" splits its columns (a left part and a right part).
            directions = []
            if self._can_split(h):
                directions.append("rows")
            if self._can_split(w):
                directions.append("cols")
            direction = directions[
                int(torch.randint(len(directions), (1,), generator=rng))
            ]

            side = h if direction == "rows" else w
            position = int(
                torch.randint(
                    self.min_side, side - self.min_side + 1, (1,), generator=rng
                )
            )
            if direction == "rows":
                first = (top, left, position, w)
                second = (top + position, left, h - position, w)
            else:
                first = (top, left, h, position)
                second = (top, left + position, h, w - position)
            pieces[chosen] = first
            pieces.append(second)
        return pieces

    def sample(
        self, height: int, width: int, rng: torch.Generator
    ) -> Int64[Tensor, "n 2"]:
        pieces = self.cut(height, width, rng)
        sizes = torch.tensor([[h, w] for _, _, h, w in pieces], dtype=torch.int64)
        order = torch.randperm(len(pieces), generator=rng)
        return sizes[order]

    def _can_split(self, side: int) -> bool:
        """Whether a side is long enough to split into two parts of min_side."""
        return side >= 2 * self.min_side
