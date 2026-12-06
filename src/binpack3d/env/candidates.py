"""Candidates: where each item may be placed in each bin, and where it comes to rest.

A box is six numbers, its low and high corner: ``(x_lo, y_lo, z_lo, x_hi, y_hi,
z_hi)``, in metres. All coordinates live on a lattice of pitch ``tolerance``, and
two coordinates are compared with a margin of half a pitch.

The candidates of a bin are built in four stages, one function each:

1. ``corner_points``: the points where a new box may be attached.
2. ``candidate_footprints``: the top-view rectangle that each item gets at each
   point, for each of its four corners.
3. ``landing_heights``: the height at which each footprint comes to rest.
4. ``legal_candidates``: the landed boxes, and which of them are legal.

``landed_candidates`` runs the four stages in this order.
"""

import torch
from jaxtyping import Bool, Float32, Int64, Shaped
from torch import Tensor

from binpack3d.env.indexing import NUM_CORNERS, candidate_count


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

    ``live[b, s, q]`` is true when all of these hold:

    - the source exists (the floor always does, a box when its row is below
      ``count``);
    - the point is not covered: it does not lie strictly inside the footprint
      of a box placed later than its source, by more than half a pitch on both
      axes. Rows are in placement order, so "later than source s" means
      "row >= s"; every box is later than the floor;
    - the point is not a copy: no earlier point in table order (lower source,
      then lower corner code) that exists and is not covered lies at the same
      place, within half a pitch on both axes. So each place gives its
      candidates once.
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
    uncovered: Bool[Tensor, "B max_items+1 4"] = exists[:, :, None] & ~covered

    # Copies: test every point against every other point of the same bin, in
    # table order, flattened to one axis of num_points = 4 * (max_items + 1).
    num_points = NUM_CORNERS * (max_items + 1)
    flat_points: Float32[Tensor, "B num_points 2"] = points.reshape(B, num_points, 2)
    flat_uncovered: Bool[Tensor, "B num_points"] = uncovered.reshape(B, num_points)
    same_place: Bool[Tensor, "B num_points num_points"] = (
        (flat_points[:, :, None, :] - flat_points[:, None, :, :]).abs() <= half
    ).all(dim=3)
    index = torch.arange(num_points, device=device)
    # earlier[i, j]: point j comes before point i in table order.
    earlier: Bool[Tensor, "num_points num_points"] = index[None, :] < index[:, None]

    # Point i is a copy when some earlier point j at the same place exists and
    # is not covered. Only such a j counts: the points of boxes not placed yet
    # sit at (0, 0), and the copy of a covered point must stay live.
    duplicate: Bool[Tensor, "B num_points"] = (
        same_place & earlier[None, :, :] & flat_uncovered[:, None, :]
    ).any(dim=2)

    live = uncovered & ~duplicate.reshape(B, max_items + 1, NUM_CORNERS)
    return points, live


def _flatten_table(
    values: Shaped[Tensor, "B _ _ _ _ *rest"], m: int, num_sources: int
) -> Shaped[Tensor, "B C *rest"]:
    """Spread a quantity over the candidate table and flatten the table.

    After the batch axis, ``values`` has the four table axes ``(item, source,
    source_corner, box_corner)``, each of full size or of size 1, and then any
    other axes. The four axes are flattened row-major, so entry ``c`` of the
    result belongs to the candidate with flat index ``c``. This is the only
    place where the table becomes a list; the index arithmetic itself lives in
    ``binpack3d.env.indexing``.
    """
    B = values.shape[0]
    rest = values.shape[5:]
    C = candidate_count(m, num_sources - 1)
    table = (B, m, num_sources, NUM_CORNERS, NUM_CORNERS)
    return values.expand(*table, *rest).reshape(B, C, *rest)


def candidate_footprints(
    points: Float32[Tensor, "B num_sources 4 2"],
    items: Float32[Tensor, "B m 3"],
    tolerance: float,
) -> tuple[
    Float32[Tensor, "B 16*m*num_sources 2"], Float32[Tensor, "B 16*m*num_sources 2"]
]:
    """The top-view rectangle of every candidate: its low and its high xy corner.

    Candidate ``(item, source, source_corner, box_corner)`` puts corner
    ``box_corner`` of the item on the point of ``(source, source_corner)``.
    Corner ``k = b1 + 2 * b2`` of the item is its high-x side when ``b1 = 1``
    and its high-y side when ``b2 = 1``, so the item extends to the low side of
    the point on every axis whose bit is 1.

    Nothing is checked here: a footprint may lie outside the floor, and its
    point may not be live. ``legal_candidates`` decides that.
    """
    m, num_sources = items.shape[1], points.shape[1]

    # Which side of the new box sits on the point, per box corner k.
    high_side: Float32[Tensor, "4 2"] = points.new_tensor(
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
    )

    # Axes: (B, item, source, source_corner, box_corner, xy).
    point = points[:, None, :, :, None, :]  # (B, 1, num_sources, 4, 1, 2)
    size_xy = items[:, :, None, None, None, :2]  # (B, m, 1, 1, 1, 2)
    low_xy: Float32[Tensor, "B m num_sources 4 4 2"] = snap_to_lattice(
        point - high_side * size_xy, tolerance
    )
    high_xy: Float32[Tensor, "B m num_sources 4 4 2"] = snap_to_lattice(
        low_xy + size_xy, tolerance
    )
    return (
        _flatten_table(low_xy, m, num_sources),
        _flatten_table(high_xy, m, num_sources),
    )


def landing_heights(
    low_xy: Float32[Tensor, "B C 2"],
    high_xy: Float32[Tensor, "B C 2"],
    boxes: Float32[Tensor, "B max_items 6"],
    count: Int64[Tensor, " B"],
    tolerance: float,
) -> Float32[Tensor, "B C"]:
    """The height at which every candidate footprint comes to rest.

    A footprint rests on the highest placed box whose footprint overlaps it by
    more than half a pitch on both axes, or on the floor (height 0) when no box
    does. Footprints that only touch have a shared span of 0, so they do not
    overlap. There is no support or stability condition.

    Every footprint is tested only against box rows up to ``n = max(count)``
    (rows past ``n`` are empty in every bin), so the largest tensor here has
    ``B * C * n`` entries.
    """
    B, C, _ = low_xy.shape
    n = int(count.max()) if B > 0 else 0
    if n == 0 or C == 0:
        return low_xy.new_zeros(B, C)

    half = tolerance / 2
    used_boxes: Float32[Tensor, "B n 6"] = boxes[:, :n, :]

    # The shared span of each candidate footprint and each placed box footprint.
    span: Float32[Tensor, "B C n 2"] = torch.minimum(
        high_xy[:, :, None, :], used_boxes[:, None, :, 3:5]
    ) - torch.maximum(low_xy[:, :, None, :], used_boxes[:, None, :, 0:2])
    row = torch.arange(n, device=boxes.device)
    placed: Bool[Tensor, "B n"] = row[None, :] < count[:, None]
    overlaps: Bool[Tensor, "B C n"] = placed[:, None, :] & (span > half).all(dim=3)

    # The floor is at height 0 and every top is positive, so filling with 0
    # gives "the highest overlapping top, or the floor".
    tops: Float32[Tensor, "B C n"] = used_boxes[:, None, :, 5].expand(B, C, n)
    return torch.where(overlaps, tops, 0.0).amax(dim=2)


def legal_candidates(
    low_xy: Float32[Tensor, "B C 2"],
    high_xy: Float32[Tensor, "B C 2"],
    low_z: Float32[Tensor, "B C"],
    items: Float32[Tensor, "B m 3"],
    live: Bool[Tensor, "B num_sources 4"],
    count: Int64[Tensor, " B"],
    bin_size: Float32[Tensor, " 3"],
    tolerance: float,
) -> tuple[Float32[Tensor, "B C 6"], Bool[Tensor, "B C"]]:
    """The landed box of every candidate, and whether the placement is legal.

    ``valid[b, c]`` is true exactly when all of these hold:

    - the item is present (a zero row is "no item");
    - the point is live;
    - the footprint lies inside the floor;
    - the top does not exceed the bin height;
    - the box list has a free row (``count < max_items``).

    Points at the same place are given once (see ``corner_points``). Two
    different points can still give the same box, for an item whose side
    equals their distance; both candidates are then valid.

    ``candidates[b, c]`` is the landed box of a valid candidate, and all zeros
    for an invalid one.
    """
    m, num_sources = items.shape[1], live.shape[1]
    max_items = num_sources - 1  # source 0 is the floor
    half = tolerance / 2

    # The top of every landed box: the height of its item above where it rests.
    size_z: Float32[Tensor, "B C"] = _flatten_table(
        items[:, :, None, None, None, 2], m, num_sources
    )
    high_z: Float32[Tensor, "B C"] = snap_to_lattice(low_z + size_z, tolerance)

    # Two conditions that hold for a whole slice of the table: the item for
    # every candidate of that item, the point for every candidate at that point.
    item_has_size: Bool[Tensor, "B m"] = (items != 0).any(dim=2)
    item_present: Bool[Tensor, "B C"] = _flatten_table(
        item_has_size[:, :, None, None, None], m, num_sources
    )
    point_live: Bool[Tensor, "B C"] = _flatten_table(
        live[:, None, :, :, None], m, num_sources
    )

    inside_floor: Bool[Tensor, "B C"] = (low_xy >= -half).all(dim=2) & (
        high_xy - bin_size[:2] <= half
    ).all(dim=2)
    under_height: Bool[Tensor, "B C"] = high_z - bin_size[2] <= half
    has_free_row: Bool[Tensor, "B 1"] = (count < max_items)[:, None]
    valid: Bool[Tensor, "B C"] = (
        item_present & point_live & inside_floor & under_height & has_free_row
    )

    candidates = torch.cat(
        [low_xy, low_z[:, :, None], high_xy, high_z[:, :, None]], dim=2
    )  # (B, C, 6)
    candidates = torch.where(
        valid[:, :, None], candidates, torch.zeros_like(candidates)
    )
    return candidates, valid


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

    This is the set of legal actions of a state. The candidates form a table
    with axes ``(item, source, source_corner, box_corner)`` (see
    ``binpack3d.env.indexing``), flattened row-major, so entry ``c`` is the
    candidate with flat index ``c``.

    ``candidates[b, c]`` is the box that candidate ``c`` adds to bin ``b``, and
    all zeros when ``valid[b, c]`` is false. The four stages below build it;
    each one states its own rule.
    """
    # 1. Where a box may be attached: the corners of the floor and of the boxes.
    points, live = corner_points(boxes, count, bin_size, tolerance)
    # 2. The footprint of each item at each point, for each of its four corners.
    low_xy, high_xy = candidate_footprints(points, items, tolerance)
    # 3. Landing: the height at which each footprint comes to rest.
    low_z = landing_heights(low_xy, high_xy, boxes, count, tolerance)
    # 4. The landed boxes, and which of them are legal placements.
    return legal_candidates(
        low_xy, high_xy, low_z, items, live, count, bin_size, tolerance
    )
