"""Candidates: where each item may be placed in each bin, and where it comes to rest.

A box is six numbers, its low and high corner: ``(x_lo, y_lo, z_lo, x_hi, y_hi,
z_hi)``, in metres. All coordinates live on a lattice of pitch ``tolerance``, and
two coordinates are compared with a margin of half a pitch.
"""

import torch
from jaxtyping import Bool, Float32, Int64
from torch import Tensor

from binpack3d.indexing import candidate_count


def snap_to_lattice(
    values: Float32[Tensor, "*shape"], tolerance: float
) -> Float32[Tensor, "*shape"]:
    """Round every value to the nearest lattice point, a multiple of ``tolerance``.

    ``snap(v) = round(v / tolerance) / (1 / tolerance)``. The last step divides
    by ``1 / tolerance``. Multiplying by ``tolerance`` instead misses the
    float32 nearest to the lattice point for about 30% of the lattice points
    (measured at ``tolerance = 1e-4`` for the first ``2**18`` points); the
    division hits it for all of them. Both divisors are float32 tensors on the
    device of ``values``, so the two divisions are true float32 divisions on
    every device.
    """
    pitch = values.new_tensor(tolerance)
    points_per_metre = values.new_tensor(1.0 / tolerance)
    return torch.round(values / pitch) / points_per_metre


def corner_points(
    boxes: Float32[Tensor, "B max_items 6"],
    count: Int64[Tensor, " B"],
    bin_size: Float32[Tensor, " 3"],
    tolerance: float,
) -> tuple[
    Float32[Tensor, "B max_items+1 4 2"],
    Bool[Tensor, "B max_items+1 4"],
]:
    """The corner points of every bin, and which of them are live.

    ``points[b, s, q]`` is corner ``q`` of the top-view rectangle of source
    ``s``: the pallet floor for ``s = 0``, the box in row ``s - 1`` otherwise.
    Corner ``q = b1 + 2 * b2`` takes the high-x side when ``b1 = 1`` and the
    high-y side when ``b2 = 1``.

    ``live[b, s, q]`` is true when the source exists (the floor always does, a
    box when its row is below ``count``) and the point is not covered. A point
    is covered when it lies strictly inside the footprint of a box placed later
    than its source, by more than half a pitch on both axes. Rows are in
    placement order, so "later than source s" means "row >= s"; every box is
    later than the floor.
    """
    B, max_items, _ = boxes.shape
    device = boxes.device
    half = tolerance / 2

    # The top-view rectangle (x_lo, y_lo, x_hi, y_hi) of every source: the
    # floor [0, X] x [0, Y] first, then the footprint of every box row.
    floor = boxes.new_zeros(B, 1, 4)
    floor[:, 0, 2] = bin_size[0]
    floor[:, 0, 3] = bin_size[1]
    footprints = boxes[:, :, [0, 1, 3, 4]]  # (B, max_items, 4)
    rectangles = torch.cat([floor, footprints], dim=1)  # (B, max_items + 1, 4)
    x_lo, y_lo, x_hi, y_hi = rectangles.unbind(dim=2)  # each (B, max_items + 1)

    # The four corners in corner-code order 0, 1, 2, 3.
    xs = torch.stack([x_lo, x_hi, x_lo, x_hi], dim=2)  # (B, max_items + 1, 4)
    ys = torch.stack([y_lo, y_lo, y_hi, y_hi], dim=2)
    points = torch.stack([xs, ys], dim=3)  # (B, max_items + 1, 4, 2)

    # Source s exists when s = 0 (the floor) or its box row s - 1 is placed.
    source = torch.arange(max_items + 1, device=device)
    exists = source[None, :] <= count[:, None]  # (B, max_items + 1)

    # Test every point against every box row: (B, max_items + 1, 4, max_items).
    row = torch.arange(max_items, device=device)
    placed = row[None, :] < count[:, None]  # (B, max_items)
    later = row[None, :] >= source[:, None]  # (max_items + 1, max_items)
    point_x = xs[:, :, :, None]
    point_y = ys[:, :, :, None]
    strictly_inside = (
        (point_x - boxes[:, None, None, :, 0] > half)
        & (boxes[:, None, None, :, 3] - point_x > half)
        & (point_y - boxes[:, None, None, :, 1] > half)
        & (boxes[:, None, None, :, 4] - point_y > half)
    )
    covering = strictly_inside & placed[:, None, None, :] & later[None, :, None, :]
    covered = covering.any(dim=3)  # (B, max_items + 1, 4)

    live = exists[:, :, None] & ~covered
    return points, live


def landed_candidates(
    boxes: Float32[Tensor, "B max_items 6"],
    count: Int64[Tensor, " B"],
    items: Float32[Tensor, "B m 3"],
    bin_size: Float32[Tensor, " 3"],
    tolerance: float,
) -> tuple[
    Float32[Tensor, "B 16*m*(max_items+1) 6"],
    Bool[Tensor, "B 16*m*(max_items+1)"],
]:
    """Every candidate placement of the first m visible items, landed and checked.

    The candidates form a table with axes ``(item, source, source_corner,
    box_corner)`` (see ``binpack3d.indexing``), flattened row-major, so entry
    ``c`` is the candidate with flat index ``c``.

    A candidate puts corner ``box_corner`` of the item on the point of
    ``(source, source_corner)``. It then rests on the highest placed box whose
    footprint overlaps its own by more than half a pitch on both axes, or on the
    floor. There is no support or stability condition.

    ``valid[b, c]`` is true exactly when the placement is legal: the item is
    present (a zero row is "no item"), the point is live, the footprint lies
    inside the floor, the top does not exceed the bin height, and the box list
    has a free row. Two candidates that give the same box are both valid.

    ``candidates[b, c]`` is the landed box of a valid candidate, and all zeros
    for an invalid one.
    """
    B, max_items, _ = boxes.shape
    m = items.shape[1]
    num_sources = max_items + 1
    device = boxes.device
    half = tolerance / 2

    points, live = corner_points(boxes, count, bin_size, tolerance)

    # Which side of the new box sits on the point, per box corner k = b1 + 2 * b2:
    # the box extends to the low side of the point on an axis whose bit is 1.
    high_side = boxes.new_tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])

    # The footprint of every table entry. Axes: (B, m, source, q, k, xy).
    point = points[:, None, :, :, None, :]  # (B, 1, num_sources, 4, 1, 2)
    size_xy = items[:, :, None, None, None, :2]  # (B, m, 1, 1, 1, 2)
    low_xy = snap_to_lattice(point - high_side * size_xy, tolerance)
    high_xy = snap_to_lattice(low_xy + size_xy, tolerance)

    # Flatten the four table axes. Row-major order is the candidate index, so
    # the index arithmetic lives in binpack3d.indexing only.
    table = (B, m, num_sources, 4, 4)
    C = candidate_count(m, max_items)
    low_xy = low_xy.reshape(B, C, 2)
    high_xy = high_xy.reshape(B, C, 2)
    size_z = items[:, :, None, None, None, 2].expand(table).reshape(B, C)
    item_present = (items != 0).any(dim=2)  # (B, m)
    item_present = item_present[:, :, None, None, None].expand(table).reshape(B, C)
    point_live = live[:, None, :, :, None].expand(table).reshape(B, C)

    # Landing. Test every candidate footprint against every box footprint,
    # (B, C, max_items): they overlap when the shared span exceeds half a pitch
    # on both axes. Footprints that only touch have a span of 0.
    span = torch.minimum(high_xy[:, :, None, :], boxes[:, None, :, 3:5]) - (
        torch.maximum(low_xy[:, :, None, :], boxes[:, None, :, 0:2])
    )  # (B, C, max_items, 2)
    row = torch.arange(max_items, device=device)
    placed = row[None, :] < count[:, None]  # (B, max_items)
    overlaps = placed[:, None, :] & (span > half).all(dim=3)  # (B, C, max_items)
    tops = boxes[:, None, :, 5].expand(B, C, max_items)
    # The floor is at height 0 and every top is positive, so filling with 0
    # gives "the highest overlapping top, or the floor".
    low_z = torch.where(overlaps, tops, torch.zeros_like(tops)).amax(dim=2)  # (B, C)
    high_z = snap_to_lattice(low_z + size_z, tolerance)

    # Validity: the placement is legal, and nothing else.
    inside_floor = (low_xy >= -half).all(dim=2) & (high_xy - bin_size[:2] <= half).all(
        dim=2
    )
    under_height = high_z - bin_size[2] <= half
    has_free_row = (count < max_items)[:, None]  # (B, 1)
    valid = item_present & point_live & inside_floor & under_height & has_free_row

    candidates = torch.cat(
        [low_xy, low_z[:, :, None], high_xy, high_z[:, :, None]], dim=2
    )  # (B, C, 6)
    candidates = torch.where(
        valid[:, :, None], candidates, torch.zeros_like(candidates)
    )
    return candidates, valid
