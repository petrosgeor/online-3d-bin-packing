"""Tests for the lattice rule, the corner points and the landed candidates."""

import numpy as np
import pytest
import torch
from torch import Tensor

from binpack3d.env.candidates import (
    candidate_footprints,
    corner_points,
    landed_candidates,
    landing_heights,
    legal_candidates,
    snap_to_lattice,
)
from binpack3d.env.indexing import candidate_count, candidate_index_from_parts

TOLERANCE = 1e-4
HALF = TOLERANCE / 2

# Box A of most scenarios: placed first, in the floor corner (0, 0).
BOX_A = (0.0, 0.0, 0.0, 0.3, 0.2, 0.1)


def _boxes(
    rows: list[tuple[float, ...]], max_items: int, device: str
) -> tuple[Tensor, Tensor]:
    """One bin's box list ``(1, max_items, 6)`` and its count ``(1,)``."""
    boxes = torch.zeros(1, max_items, 6, dtype=torch.float32, device=device)
    for row, values in enumerate(rows):
        boxes[0, row] = torch.tensor(values, dtype=torch.float32)
    count = torch.tensor([len(rows)], dtype=torch.int64, device=device)
    return boxes, count


def _items(rows: list[tuple[float, float, float]], device: str) -> Tensor:
    """One bin's selectable items ``(1, m, 3)``."""
    return torch.tensor([rows], dtype=torch.float32, device=device)


def _bin(sizes: tuple[float, float, float], device: str) -> Tensor:
    return torch.tensor(sizes, dtype=torch.float32, device=device)


def _index(
    item: int, source: int, source_corner: int, box_corner: int, m: int, max_items: int
) -> int:
    parts = [torch.tensor(v) for v in (item, source, source_corner, box_corner)]
    return int(
        candidate_index_from_parts(*parts, selection_window=m, max_items=max_items)
    )


def _assert_box(actual: Tensor, expected: tuple[float, ...]) -> None:
    """A box equals six expected numbers within half a lattice pitch."""
    want = torch.tensor(expected, dtype=torch.float32, device=actual.device)
    assert torch.allclose(actual, want, rtol=0.0, atol=HALF), (
        f"got {actual.tolist()}, expected {expected}"
    )


# --- snap_to_lattice -----------------------------------------------------------


def test_snap_removes_a_subtraction_error(device: str) -> None:
    # In float32, 0.2 - 0.15 is 0.049999997, one step below the literal 0.05.
    difference = torch.tensor(0.2, device=device) - torch.tensor(0.15, device=device)
    literal = torch.tensor(0.05, device=device)
    assert difference != literal
    assert snap_to_lattice(difference, TOLERANCE) == literal


def test_snap_removes_an_accumulated_error(device: str) -> None:
    # Ten float32 sums of 0.1 give 1.0000001.
    total = torch.tensor(0.0, device=device)
    for _ in range(10):
        total = total + torch.tensor(0.1, device=device)
    assert total != torch.tensor(1.0, device=device)
    assert snap_to_lattice(total, TOLERANCE) == torch.tensor(1.0, device=device)


def test_snap_rounds_to_the_nearest_lattice_point(device: str) -> None:
    value = torch.tensor(0.12345678, device=device)
    snapped = snap_to_lattice(value, TOLERANCE)
    assert snapped == torch.tensor(0.1235, device=device)
    assert snapped.dtype == torch.float32


@pytest.mark.parametrize("ulps", [-3, -2, -1, 0, 1, 2, 3])
def test_snap_is_exact_on_the_whole_lattice(device: str, ulps: int) -> None:
    """Every lattice point up to the largest bin side, 2**18 pitches, is recovered.

    The input is the lattice value moved by a few float32 steps, as arithmetic
    on coordinates would move it. The expected output is the float32 nearest to
    the true lattice point, computed in float64 on the CPU, so passing on every
    device also means that the devices agree with each other.
    """
    indices = np.arange(0, 2**18 + 1)
    nearest = torch.from_numpy((indices * 1e-4).astype(np.float32)).to(device)
    moved = nearest.clone()
    direction = torch.full_like(moved, float("inf") if ulps > 0 else float("-inf"))
    for _ in range(abs(ulps)):
        moved = torch.nextafter(moved, direction)
    assert torch.equal(snap_to_lattice(moved, TOLERANCE), nearest)


# --- corner_points -------------------------------------------------------------


def test_points_of_an_empty_bin(device: str) -> None:
    boxes, count = _boxes([], max_items=3, device=device)
    points, live = corner_points(boxes, count, _bin((1.2, 0.8, 1.0), device), TOLERANCE)
    assert points.shape == (1, 4, 4, 2)
    assert live.shape == (1, 4, 4)
    expected = torch.tensor(
        [[0.0, 0.0], [1.2, 0.0], [0.0, 0.8], [1.2, 0.8]], device=device
    )
    assert torch.allclose(points[0, 0], expected, rtol=0.0, atol=HALF)
    # The pallet corners are points; the sources of boxes not placed are not.
    assert live[0, 0].all()
    assert not live[0, 1:].any()


def test_points_of_a_placed_box(device: str) -> None:
    boxes, count = _boxes([BOX_A], max_items=3, device=device)
    points, live = corner_points(boxes, count, _bin((1.0, 1.0, 1.0), device), TOLERANCE)
    # The box placed first is source 1.
    expected = torch.tensor(
        [[0.0, 0.0], [0.3, 0.0], [0.0, 0.2], [0.3, 0.2]], device=device
    )
    assert torch.allclose(points[0, 1], expected, rtol=0.0, atol=HALF)
    # Corner 0 of the box is the pallet corner (0, 0), an earlier point.
    assert not live[0, 1, 0]
    assert live[0, 1, 1:].all()
    assert not live[0, 2:].any()


def test_corner_code_of_a_rectangle(device: str) -> None:
    # A rectangle from x 0.2..0.5 and y 0.1..0.4: corner b = b1 + 2 * b2.
    boxes, count = _boxes([(0.2, 0.1, 0.0, 0.5, 0.4, 0.1)], max_items=2, device=device)
    points, _ = corner_points(boxes, count, _bin((1.0, 1.0, 1.0), device), TOLERANCE)
    expected = torch.tensor(
        [[0.2, 0.1], [0.5, 0.1], [0.2, 0.4], [0.5, 0.4]], device=device
    )
    assert torch.allclose(points[0, 1], expected, rtol=0.0, atol=HALF)


def test_a_later_box_covers_a_point_but_not_a_point_on_its_edge(device: str) -> None:
    later = (0.0, 0.0, 0.1, 0.4, 0.4, 0.2)
    boxes, count = _boxes([BOX_A, later], max_items=3, device=device)
    _, live = corner_points(boxes, count, _bin((1.0, 1.0, 1.0), device), TOLERANCE)
    # Corner 3 of A, (0.3, 0.2), lies strictly inside the later footprint.
    assert not live[0, 1, 3]
    # Corner 1 of A, (0.3, 0), lies on the edge y = 0 of the later footprint.
    assert live[0, 1, 1]
    # Corner 2 of A lies on the edge x = 0. (Corner 0 of A is the pallet
    # corner (0, 0), so it is a copy.)
    assert live[0, 1, 2]
    # The later box's own corners are points, except corner 0, at (0, 0).
    assert not live[0, 2, 0]
    assert live[0, 2, 1:].all()


def test_an_earlier_box_does_not_cover_a_point(device: str) -> None:
    second = (0.0, 0.0, 0.1, 0.2, 0.1, 0.2)
    boxes, count = _boxes([BOX_A, second], max_items=3, device=device)
    _, live = corner_points(boxes, count, _bin((1.0, 1.0, 1.0), device), TOLERANCE)
    # Corner 3 of the second box, (0.2, 0.1), is strictly inside A's footprint,
    # but A was placed earlier.
    assert live[0, 2, 3]


def test_pallet_corners_stay_points(device: str) -> None:
    # A box that fills the whole floor touches every pallet corner only on its edge.
    boxes, count = _boxes([(0.0, 0.0, 0.0, 1.0, 1.0, 0.1)], max_items=2, device=device)
    _, live = corner_points(boxes, count, _bin((1.0, 1.0, 1.0), device), TOLERANCE)
    assert live[0, 0].all()
    # The box's corners are the pallet corners again, so they are copies.
    assert not live[0, 1].any()


def test_a_copy_of_an_earlier_point_is_not_live(device: str) -> None:
    second = (0.3, 0.0, 0.0, 0.5, 0.2, 0.2)
    boxes, count = _boxes([BOX_A, second], max_items=3, device=device)
    _, live = corner_points(boxes, count, _bin((1.0, 1.0, 1.0), device), TOLERANCE)
    # Corners 1 and 3 of A, (0.3, 0) and (0.3, 0.2), are also corners 0 and 2
    # of the second box.
    assert live[0, 1, 1] and live[0, 1, 3]
    assert not live[0, 2, 0] and not live[0, 2, 2]
    assert live[0, 2, 1] and live[0, 2, 3]


def test_a_copy_of_a_covered_point_stays_live(device: str) -> None:
    # Corner 3 of A, (0.3, 0.2), is covered by the second box. The third box
    # has its corner 0 there too; no box placed after it covers it.
    cover = (0.2, 0.1, 0.1, 0.4, 0.3, 0.2)
    third = (0.3, 0.2, 0.0, 0.5, 0.4, 0.1)
    boxes, count = _boxes([BOX_A, cover, third], max_items=4, device=device)
    _, live = corner_points(boxes, count, _bin((1.0, 1.0, 1.0), device), TOLERANCE)
    assert not live[0, 1, 3]
    assert live[0, 3, 0]


# --- landed_candidates: footprint and landing ----------------------------------


def _land(
    rows: list[tuple[float, ...]],
    items: list[tuple[float, float, float]],
    device: str,
    bin_size: tuple[float, float, float] = (1.0, 1.0, 1.0),
    max_items: int = 4,
) -> tuple[Tensor, Tensor]:
    """Candidates ``(C, 6)`` and validity ``(C,)`` of one bin."""
    boxes, count = _boxes(rows, max_items, device)
    candidates, valid = landed_candidates(
        boxes, count, _items(items, device), _bin(bin_size, device), TOLERANCE
    )
    assert candidates.shape == (1, candidate_count(len(items), max_items), 6)
    assert valid.shape == candidates.shape[:2]
    return candidates[0], valid[0]


def test_footprint_with_corner_0_on_the_point(device: str) -> None:
    candidates, valid = _land([], [(0.3, 0.2, 0.1)], device)
    c = _index(0, source=0, source_corner=0, box_corner=0, m=1, max_items=4)
    assert valid[c]
    _assert_box(candidates[c], (0.0, 0.0, 0.0, 0.3, 0.2, 0.1))


def test_footprint_with_corner_3_on_the_point(device: str) -> None:
    candidates, valid = _land([], [(0.3, 0.2, 0.1)], device)
    c = _index(0, source=0, source_corner=3, box_corner=3, m=1, max_items=4)
    assert valid[c]
    _assert_box(candidates[c], (0.7, 0.8, 0.0, 1.0, 1.0, 0.1))


def test_landing_on_a_box(device: str) -> None:
    candidates, valid = _land([BOX_A], [(0.2, 0.2, 0.2)], device)
    # The pallet corner (0, 0); A's own corner 0 there is a copy of it.
    c = _index(0, source=0, source_corner=0, box_corner=0, m=1, max_items=4)
    assert valid[c]
    _assert_box(candidates[c], (0.0, 0.0, 0.1, 0.2, 0.2, 0.3))


def test_touching_footprints_do_not_stack(device: str) -> None:
    candidates, valid = _land([BOX_A], [(0.2, 0.2, 0.2)], device)
    c = _index(0, source=1, source_corner=1, box_corner=0, m=1, max_items=4)
    assert valid[c]
    _assert_box(candidates[c], (0.3, 0.0, 0.0, 0.5, 0.2, 0.2))


def test_overhang_is_allowed(device: str) -> None:
    candidates, valid = _land([BOX_A], [(0.5, 0.2, 0.2)], device)
    # The pallet corner (0, 0); A's own corner 0 there is a copy of it.
    c = _index(0, source=0, source_corner=0, box_corner=0, m=1, max_items=4)
    assert valid[c]
    _assert_box(candidates[c], (0.0, 0.0, 0.1, 0.5, 0.2, 0.3))


def test_a_rounding_error_does_not_create_an_overlap(device: str) -> None:
    # A is taller than B. The candidate has B's footprint; its low x is the
    # float32 difference 0.2 - 0.15 = 0.049999997, which would overlap A.
    box_a = (0.0, 0.0, 0.0, 0.05, 0.2, 0.3)
    box_b = (0.05, 0.0, 0.0, 0.2, 0.2, 0.1)
    candidates, valid = _land([box_a, box_b], [(0.15, 0.2, 0.1)], device)
    c = _index(0, source=2, source_corner=1, box_corner=1, m=1, max_items=4)
    assert valid[c]
    # It rests on B (top 0.1), not on A (top 0.3).
    _assert_box(candidates[c], (0.05, 0.0, 0.1, 0.2, 0.2, 0.2))


def test_ten_boxes_fill_a_side_exactly(device: str) -> None:
    max_items = 12
    bin_size = (1.0, 0.5, 0.5)
    rows: list[tuple[float, ...]] = []
    for number in range(10):
        candidates, valid = _land(
            rows, [(0.1, 0.1, 0.1)], device, bin_size=bin_size, max_items=max_items
        )
        if number == 0:
            c = _index(0, source=0, source_corner=0, box_corner=0, m=1, max_items=12)
        else:
            # Corner 0 of the new box on corner 1 of the previous box.
            c = _index(
                0, source=number, source_corner=1, box_corner=0, m=1, max_items=12
            )
        assert valid[c], f"box {number} is not valid"
        rows.append(tuple(candidates[c].tolist()))

    assert rows[9][3] == pytest.approx(1.0, abs=HALF)
    # An eleventh box in the row would leave the floor.
    _, valid = _land(
        rows, [(0.1, 0.1, 0.1)], device, bin_size=bin_size, max_items=max_items
    )
    c = _index(0, source=10, source_corner=1, box_corner=0, m=1, max_items=12)
    assert not valid[c]


# --- landed_candidates: validity -----------------------------------------------


def test_valid_candidates_of_an_empty_bin(device: str) -> None:
    max_items = 4
    _, valid = _land([], [(0.3, 0.2, 0.1)], device, max_items=max_items)
    expected = sorted(
        _index(0, source=0, source_corner=q, box_corner=q, m=1, max_items=max_items)
        for q in range(4)
    )
    assert valid.nonzero().flatten().tolist() == expected


def test_outside_the_floor_is_invalid(device: str) -> None:
    _, valid = _land([], [(0.3, 0.2, 0.1)], device)
    # Corner 1 of the box on the pallet corner (0, 0): its low x would be -0.3.
    c = _index(0, source=0, source_corner=0, box_corner=1, m=1, max_items=4)
    assert not valid[c]


def test_above_the_bin_height_is_invalid(device: str) -> None:
    _, valid = _land([BOX_A], [(0.2, 0.2, 0.2)], device, bin_size=(1.0, 1.0, 0.25))
    # On top of A the box would reach z = 0.3.
    c = _index(0, source=1, source_corner=0, box_corner=0, m=1, max_items=4)
    assert not valid[c]
    # Beside A it rests on the floor and reaches z = 0.2.
    c = _index(0, source=1, source_corner=1, box_corner=0, m=1, max_items=4)
    assert valid[c]


def test_a_box_that_reaches_the_bin_height_exactly_is_valid(device: str) -> None:
    _, valid = _land([BOX_A], [(0.2, 0.2, 0.2)], device, bin_size=(1.0, 1.0, 0.3))
    # The pallet corner (0, 0); A's own corner 0 there is a copy of it.
    c = _index(0, source=0, source_corner=0, box_corner=0, m=1, max_items=4)
    assert valid[c]


def test_a_source_not_placed_yet_is_invalid(device: str) -> None:
    max_items = 4
    _, valid = _land([BOX_A], [(0.2, 0.2, 0.2)], device, max_items=max_items)
    table = valid.reshape(1, max_items + 1, 4, 4)
    assert not table[:, 2:].any()
    assert table[:, 1].any()


def test_an_absent_item_is_invalid(device: str) -> None:
    max_items = 4
    _, valid = _land(
        [BOX_A], [(0.2, 0.2, 0.2), (0.0, 0.0, 0.0)], device, max_items=max_items
    )
    table = valid.reshape(2, max_items + 1, 4, 4)
    assert table[0].any()
    assert not table[1].any()


def test_a_covered_point_is_invalid(device: str) -> None:
    max_items = 4
    later = (0.0, 0.0, 0.1, 0.4, 0.4, 0.2)
    _, valid = _land([BOX_A, later], [(0.1, 0.1, 0.1)], device, max_items=max_items)
    table = valid.reshape(1, max_items + 1, 4, 4)
    # Corner 3 of A is covered: none of its four placements is offered.
    assert not table[0, 1, 3].any()
    # Corner 1 of A is on the edge of the later box and still offers placements.
    assert table[0, 1, 1].any()


def test_a_full_box_list_has_no_valid_candidate(device: str) -> None:
    second = (0.3, 0.0, 0.0, 0.5, 0.2, 0.2)
    _, valid = _land([BOX_A, second], [(0.1, 0.1, 0.1)], device, max_items=2)
    assert not valid.any()


def test_a_place_gives_its_candidates_once(device: str) -> None:
    # Corner 0 of A and corner 0 of the pallet are the same point, (0, 0);
    # only the pallet's, the earlier one, gives candidates.
    candidates, valid = _land([BOX_A], [(0.2, 0.2, 0.2)], device)
    from_pallet = _index(0, source=0, source_corner=0, box_corner=0, m=1, max_items=4)
    from_box = _index(0, source=1, source_corner=0, box_corner=0, m=1, max_items=4)
    assert valid[from_pallet]
    assert not valid[from_box]
    _assert_box(candidates[from_pallet], (0.0, 0.0, 0.1, 0.2, 0.2, 0.3))


def test_two_points_can_still_give_the_same_box(device: str) -> None:
    # A is 0.3 wide, and so is the item. Corner 0 of the item on the pallet
    # corner (0, 0) and corner 1 of the item on A's corner (0.3, 0) give the
    # same footprint, so the same box: two different points, both valid.
    candidates, valid = _land([BOX_A], [(0.3, 0.2, 0.2)], device)
    first = _index(0, source=0, source_corner=0, box_corner=0, m=1, max_items=4)
    second = _index(0, source=1, source_corner=1, box_corner=1, m=1, max_items=4)
    assert valid[first]
    assert valid[second]
    assert torch.equal(candidates[first], candidates[second])


def test_rows_of_invalid_candidates_are_zero(device: str) -> None:
    candidates, valid = _land([BOX_A], [(0.2, 0.2, 0.2)], device)
    assert (~valid).any()
    assert (candidates[~valid] == 0).all()
    assert candidates.dtype == torch.float32


def test_bins_are_independent(device: str) -> None:
    """A batch of two different bins gives each bin its own candidates."""
    max_items = 4
    empty, empty_count = _boxes([], max_items, device)
    one, one_count = _boxes([BOX_A], max_items, device)
    boxes = torch.cat([empty, one])
    count = torch.cat([empty_count, one_count])
    items = torch.cat(
        [_items([(0.3, 0.2, 0.1)], device), _items([(0.2, 0.2, 0.2)], device)]
    )
    candidates, valid = landed_candidates(
        boxes, count, items, _bin((1.0, 1.0, 1.0), device), TOLERANCE
    )
    alone_empty = _land([], [(0.3, 0.2, 0.1)], device, max_items=max_items)
    alone_one = _land([BOX_A], [(0.2, 0.2, 0.2)], device, max_items=max_items)
    assert torch.equal(candidates[0], alone_empty[0])
    assert torch.equal(valid[0], alone_empty[1])
    assert torch.equal(candidates[1], alone_one[0])
    assert torch.equal(valid[1], alone_one[1])


# --- the stages of landed_candidates, one at a time ----------------------------


def test_footprints_of_the_four_box_corners_on_one_point(device: str) -> None:
    # Two sources (the floor and one box row) whose corners are all the point
    # (0.5, 0.4).
    points = torch.tensor([0.5, 0.4], device=device).expand(1, 2, 4, 2)
    low_xy, high_xy = candidate_footprints(
        points, _items([(0.3, 0.2, 0.1)], device), TOLERANCE
    )
    assert low_xy.shape == high_xy.shape == (1, 32, 2)
    # Rows 0..3 are source corner 0 with box corner k = 0, 1, 2, 3: the box
    # extends to the low side of the point on each axis whose bit of k is 1.
    expected_low = torch.tensor(
        [[0.5, 0.4], [0.2, 0.4], [0.5, 0.2], [0.2, 0.2]], device=device
    )
    expected_high = torch.tensor(
        [[0.8, 0.6], [0.5, 0.6], [0.8, 0.4], [0.5, 0.4]], device=device
    )
    assert torch.allclose(low_xy[0, :4], expected_low, rtol=0.0, atol=HALF)
    assert torch.allclose(high_xy[0, :4], expected_high, rtol=0.0, atol=HALF)


def test_footprints_are_not_checked(device: str) -> None:
    boxes, count = _boxes([], max_items=4, device=device)
    points, _ = corner_points(boxes, count, _bin((1.0, 1.0, 1.0), device), TOLERANCE)
    low_xy, high_xy = candidate_footprints(
        points, _items([(0.3, 0.2, 0.1)], device), TOLERANCE
    )
    # Corner 1 of the box on the pallet corner (0, 0) lies outside the floor.
    # The footprint is returned as it is; legality is a later stage.
    c = _index(0, source=0, source_corner=0, box_corner=1, m=1, max_items=4)
    want_low = torch.tensor([-0.3, 0.0], device=device)
    want_high = torch.tensor([0.0, 0.2], device=device)
    assert torch.allclose(low_xy[0, c], want_low, rtol=0.0, atol=HALF)
    assert torch.allclose(high_xy[0, c], want_high, rtol=0.0, atol=HALF)


def test_landing_heights_of_given_footprints(device: str) -> None:
    # A is low and B, beside it, is high. A third row is filled but not placed.
    box_a = (0.0, 0.0, 0.0, 0.3, 0.2, 0.1)
    box_b = (0.3, 0.0, 0.0, 0.6, 0.2, 0.4)
    boxes, count = _boxes([box_a, box_b], max_items=4, device=device)
    boxes[0, 2] = torch.tensor([0.6, 0.0, 0.0, 1.0, 0.2, 0.9], device=device)

    low_xy = torch.tensor(
        [[[0.0, 0.0], [0.2, 0.0], [0.0, 0.2], [0.7, 0.0]]], device=device
    )
    high_xy = torch.tensor(
        [[[0.3, 0.2], [0.4, 0.2], [0.3, 0.4], [0.9, 0.2]]], device=device
    )
    low_z = landing_heights(low_xy, high_xy, boxes, count, TOLERANCE)
    assert low_z.shape == (1, 4)
    # Over A only; over A and B, so on the higher one; touching A's edge, so on
    # the floor; over the row that is not placed, so on the floor.
    want = torch.tensor([[0.1, 0.4, 0.0, 0.0]], device=device)
    assert torch.allclose(low_z, want, rtol=0.0, atol=HALF)


def test_the_four_stages_give_the_landed_candidates(device: str) -> None:
    boxes, count = _boxes([BOX_A], max_items=4, device=device)
    items = _items([(0.2, 0.2, 0.2), (0.5, 0.3, 0.1)], device)
    bin_size = _bin((1.0, 1.0, 1.0), device)

    points, live = corner_points(boxes, count, bin_size, TOLERANCE)
    low_xy, high_xy = candidate_footprints(points, items, TOLERANCE)
    low_z = landing_heights(low_xy, high_xy, boxes, count, TOLERANCE)
    candidates, valid = legal_candidates(
        low_xy, high_xy, low_z, items, live, count, bin_size, TOLERANCE
    )

    expected_candidates, expected_valid = landed_candidates(
        boxes, count, items, bin_size, TOLERANCE
    )
    assert torch.equal(valid, expected_valid)
    assert torch.equal(candidates, expected_candidates)
    # A valid row is the footprint with the landing height and the item's top.
    c = _index(1, source=0, source_corner=0, box_corner=0, m=2, max_items=4)
    assert valid[0, c]
    _assert_box(candidates[0, c], (0.0, 0.0, 0.1, 0.5, 0.3, 0.2))
