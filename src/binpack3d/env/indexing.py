"""The candidate index: one integer names one candidate placement.

The candidates of one bin form a table with four axes::

    (m, max_items + 1, 4, 4)
     |        |        |  +-- box_corner k:    which corner of the new box sits on the point
     |        |        +----- source_corner q: which corner of the source is the point
     |        +-------------- source s:        0 is the pallet floor, j + 1 is the j-th placed box
     +----------------------- item i:          which of the first m visible items

The flat index is the row-major flattening of that table, the same as
``table.reshape(-1)``::

    c = 16 * (i * (max_items + 1) + s) + 4 * q + k

Corner code, used for both q and k: ``b = b1 + 2 * b2``, where ``b1 = 1`` selects
the high-x side of a top-view rectangle and ``b2 = 1`` selects its high-y side::

      y
      ^
    2 +-------+ 3
      |       |
    0 +-------+ 1 --> x
"""

import torch
from jaxtyping import Int, Int64
from torch import Tensor

NUM_CORNERS = 4
"""A top-view rectangle has four corners, coded 0..3."""


def candidate_count(selection_window: int, max_items: int) -> int:
    """The number of candidates per bin, ``C = 16 * m * (max_items + 1)``."""
    if selection_window < 1:
        raise ValueError(f"selection_window must be at least 1, got {selection_window}")
    if max_items < 1:
        raise ValueError(f"max_items must be at least 1, got {max_items}")
    return NUM_CORNERS * NUM_CORNERS * selection_window * (max_items + 1)


def candidate_index_from_parts(
    item: Int[Tensor, "*shape"],
    source: Int[Tensor, "*shape"],
    source_corner: Int[Tensor, "*shape"],
    box_corner: Int[Tensor, "*shape"],
    selection_window: int,
    max_items: int,
) -> Int64[Tensor, "*shape"]:
    """The flat candidate index of ``(item, source, source_corner, box_corner)``.

    Works elementwise. ``source`` is 0 for the pallet floor and ``j + 1`` for the
    box placed j-th in the episode (row j of the box list), so it is one more
    than the box's row. Raises ``ValueError`` when a part is out of range:
    ``0 <= item < m``, ``0 <= source <= max_items``, corners in ``0..3``.
    """
    candidate_count(selection_window, max_items)  # checks the two sizes
    num_sources = max_items + 1
    for name, part, upper in (
        ("item", item, selection_window),
        ("source", source, num_sources),
        ("source_corner", source_corner, NUM_CORNERS),
        ("box_corner", box_corner, NUM_CORNERS),
    ):
        _require_integer(name, part)
        _require_in_range(name, part, upper)

    item, source = item.to(torch.int64), source.to(torch.int64)
    source_corner, box_corner = (
        source_corner.to(torch.int64),
        box_corner.to(torch.int64),
    )
    return (
        NUM_CORNERS * NUM_CORNERS * (item * num_sources + source)
        + NUM_CORNERS * source_corner
        + box_corner
    )


def candidate_parts_from_index(
    index: Int[Tensor, "*shape"],
    selection_window: int,
    max_items: int,
) -> tuple[
    Int64[Tensor, "*shape"],
    Int64[Tensor, "*shape"],
    Int64[Tensor, "*shape"],
    Int64[Tensor, "*shape"],
]:
    """The parts ``(item, source, source_corner, box_corner)`` of a flat index.

    The inverse of ``candidate_index_from_parts``. Works elementwise. Raises
    ``ValueError`` when an index is outside ``0 .. C - 1``.
    """
    count = candidate_count(selection_window, max_items)
    num_sources = max_items + 1
    _require_integer("index", index)
    _require_in_range("index", index, count)

    index = index.to(torch.int64)
    box_corner = index % NUM_CORNERS
    source_corner = (index // NUM_CORNERS) % NUM_CORNERS
    source = (index // (NUM_CORNERS * NUM_CORNERS)) % num_sources
    item = index // (NUM_CORNERS * NUM_CORNERS * num_sources)
    return item, source, source_corner, box_corner


def _require_integer(name: str, values: Tensor) -> None:
    if (
        values.dtype.is_floating_point
        or values.dtype.is_complex
        or values.dtype == torch.bool
    ):
        raise TypeError(f"{name} must be an integer tensor, got {values.dtype}")


def _require_in_range(name: str, values: Tensor, upper: int) -> None:
    """Raise unless every value lies in ``0 .. upper - 1``."""
    bad = (values < 0) | (values >= upper)
    if bad.any():
        raise ValueError(
            f"{name} out of range: {values[bad].tolist()} not in 0..{upper - 1}"
        )
