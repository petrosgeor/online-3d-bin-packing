"""Tests for the candidate index: one integer names one candidate placement."""

import pytest
import torch

from binpack3d.env.indexing import (
    candidate_count,
    candidate_index_from_parts,
    candidate_parts_from_index,
)


def _as_tensors(*values: int, device: str) -> list[torch.Tensor]:
    return [torch.tensor([value], device=device) for value in values]


def _all_parts(m: int, max_items: int, device: str) -> list[torch.Tensor]:
    """The four index grids of the table, each of shape (m, max_items + 1, 4, 4)."""
    return list(
        torch.meshgrid(
            torch.arange(m, device=device),
            torch.arange(max_items + 1, device=device),
            torch.arange(4, device=device),
            torch.arange(4, device=device),
            indexing="ij",
        )
    )


# --- table size ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("selection_window", "max_items", "expected"),
    [(1, 50, 816), (2, 64, 2080)],
)
def test_candidate_count(selection_window: int, max_items: int, expected: int) -> None:
    assert candidate_count(selection_window, max_items) == expected


# --- parts -> index ------------------------------------------------------------


def test_index_of_the_first_candidate(device: str) -> None:
    item, source, source_corner, box_corner = _as_tensors(0, 0, 0, 0, device=device)
    index = candidate_index_from_parts(
        item, source, source_corner, box_corner, selection_window=1, max_items=50
    )
    assert index.tolist() == [0]


def test_index_from_four_parts(device: str) -> None:
    # c = 16 * (i * (P + 1) + s) + 4 * q + k = 16 * 3 + 4 * 1 + 2 = 54
    item, source, source_corner, box_corner = _as_tensors(0, 3, 1, 2, device=device)
    index = candidate_index_from_parts(
        item, source, source_corner, box_corner, selection_window=1, max_items=50
    )
    assert index.tolist() == [54]
    assert index.dtype == torch.int64
    assert index.device.type == device


@pytest.mark.parametrize(("m", "max_items"), [(1, 1), (1, 5), (2, 5), (3, 7)])
def test_index_agrees_with_row_major_flattening(
    m: int, max_items: int, device: str
) -> None:
    count = candidate_count(m, max_items)
    table = torch.arange(count, device=device).reshape(m, max_items + 1, 4, 4)
    item, source, source_corner, box_corner = _all_parts(m, max_items, device)
    index = candidate_index_from_parts(
        item, source, source_corner, box_corner, selection_window=m, max_items=max_items
    )
    assert torch.equal(index, table)


# --- index -> parts ------------------------------------------------------------


def test_parts_from_an_index(device: str) -> None:
    index = torch.tensor([54], device=device)
    parts = candidate_parts_from_index(index, selection_window=1, max_items=50)
    assert [part.tolist() for part in parts] == [[0], [3], [1], [2]]
    assert all(part.dtype == torch.int64 for part in parts)


@pytest.mark.parametrize(("m", "max_items"), [(1, 1), (1, 5), (2, 5), (3, 7)])
def test_round_trip_on_every_index(m: int, max_items: int, device: str) -> None:
    count = candidate_count(m, max_items)
    index = torch.arange(count, device=device)
    parts = candidate_parts_from_index(index, selection_window=m, max_items=max_items)
    back = candidate_index_from_parts(*parts, selection_window=m, max_items=max_items)
    assert torch.equal(back, index)


def test_parts_agree_with_row_major_flattening(device: str) -> None:
    m, max_items = 2, 5
    count = candidate_count(m, max_items)
    index = torch.arange(count, device=device).reshape(m, max_items + 1, 4, 4)
    parts = candidate_parts_from_index(index, selection_window=m, max_items=max_items)
    for part, expected in zip(parts, _all_parts(m, max_items, device), strict=True):
        assert torch.equal(part, expected)


# --- range checks --------------------------------------------------------------

# selection_window = 2 and max_items = 5: item in 0..1, source in 0..5.
_BAD_PARTS = [
    (2, 0, 0, 0),  # item == m
    (-1, 0, 0, 0),
    (0, 6, 0, 0),  # source == max_items + 1
    (0, -1, 0, 0),
    (0, 0, 4, 0),  # source corner == 4
    (0, 0, -1, 0),
    (0, 0, 0, 4),  # new-box corner == 4
    (0, 0, 0, -1),
]


@pytest.mark.parametrize("parts", _BAD_PARTS)
def test_out_of_range_parts_raise(parts: tuple[int, int, int, int]) -> None:
    item, source, source_corner, box_corner = _as_tensors(*parts, device="cpu")
    with pytest.raises(ValueError, match="out of range"):
        candidate_index_from_parts(
            item, source, source_corner, box_corner, selection_window=2, max_items=5
        )


def test_one_bad_entry_among_good_ones_raises() -> None:
    good = torch.tensor([0, 0, 0])
    box_corner = torch.tensor([0, 4, 1])
    with pytest.raises(ValueError, match="out of range"):
        candidate_index_from_parts(
            good, good, good, box_corner, selection_window=1, max_items=5
        )


@pytest.mark.parametrize("bad_index", [-1, 16 * 2 * 6])  # below 0, and C itself
def test_out_of_range_index_raises(bad_index: int) -> None:
    with pytest.raises(ValueError, match="out of range"):
        candidate_parts_from_index(
            torch.tensor([bad_index]), selection_window=2, max_items=5
        )


def test_non_integer_input_raises() -> None:
    # Under pytest the jaxtyping annotation rejects the float tensor first; without
    # the runtime shape checks, the function's own dtype check does. Both raise
    # a TypeError.
    with pytest.raises(TypeError):
        candidate_parts_from_index(torch.tensor([1.0]), selection_window=1, max_items=5)


@pytest.mark.parametrize(("selection_window", "max_items"), [(0, 5), (1, 0)])
def test_invalid_table_size_raises(selection_window: int, max_items: int) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        candidate_count(selection_window, max_items)
