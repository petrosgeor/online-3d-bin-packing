"""Tests for placing a landed box and for the arriving item."""

import pytest
import torch

from binpack3d.env.placement import append_item, place_boxes

BOX_A = (0.0, 0.0, 0.0, 0.3, 0.2, 0.1)
BOX_B = (0.3, 0.0, 0.0, 0.5, 0.2, 0.2)


def _unit_bin(device: str) -> torch.Tensor:
    return torch.tensor([1.0, 1.0, 1.0], device=device)


def test_place_appends_the_box_at_row_count(device: str) -> None:
    boxes = torch.zeros(1, 4, 6, device=device)
    boxes[0, 0] = torch.tensor(BOX_A)
    count = torch.tensor([1], device=device)
    items = torch.tensor([[[0.2, 0.2, 0.2], [0.1, 0.1, 0.1]]], device=device)
    landed = torch.tensor([BOX_B], device=device)

    new_boxes, new_count, kept, reward = place_boxes(
        boxes, count, items, torch.tensor([0], device=device), landed, _unit_bin(device)
    )

    assert new_count.tolist() == [2]
    assert torch.equal(new_boxes[0, 0], boxes[0, 0])
    assert torch.equal(new_boxes[0, 1], landed[0])
    assert (new_boxes[0, 2:] == 0).all()
    assert torch.equal(kept, items[:, 1:])
    # Volume 0.2 * 0.2 * 0.2 in a bin of volume 1.
    assert reward.tolist() == pytest.approx([0.008], rel=1e-5)
    assert reward.dtype == torch.float32


def test_place_does_not_modify_its_inputs(device: str) -> None:
    boxes = torch.zeros(1, 4, 6, device=device)
    count = torch.tensor([0], device=device)
    items = torch.tensor([[[0.3, 0.2, 0.1]]], device=device)
    landed = torch.tensor([BOX_A], device=device)
    before = (boxes.clone(), count.clone(), items.clone())

    place_boxes(
        boxes, count, items, torch.tensor([0], device=device), landed, _unit_bin(device)
    )

    assert torch.equal(boxes, before[0])
    assert torch.equal(count, before[1])
    assert torch.equal(items, before[2])


def test_reward_is_the_volume_fraction(device: str) -> None:
    boxes = torch.zeros(1, 2, 6, device=device)
    count = torch.tensor([0], device=device)
    items = torch.tensor([[[0.3, 0.2, 0.1]]], device=device)
    landed = torch.tensor([BOX_A], device=device)
    bin_size = torch.tensor([1.2, 0.8, 1.0], device=device)

    _, _, _, reward = place_boxes(
        boxes, count, items, torch.tensor([0], device=device), landed, bin_size
    )

    assert reward.tolist() == pytest.approx([0.006 / 0.96], rel=1e-5)


@pytest.mark.parametrize(
    ("item_index", "kept_slots"), [(0, [1, 2]), (1, [0, 2]), (2, [0, 1])]
)
def test_place_keeps_the_other_items_in_order(
    device: str, item_index: int, kept_slots: list[int]
) -> None:
    boxes = torch.zeros(1, 2, 6, device=device)
    count = torch.tensor([0], device=device)
    items = torch.tensor(
        [[[0.1, 0.1, 0.1], [0.2, 0.2, 0.2], [0.3, 0.3, 0.3]]], device=device
    )
    landed = torch.tensor([[0.0, 0.0, 0.0, 0.1, 0.1, 0.1]], device=device)

    _, _, kept, _ = place_boxes(
        boxes,
        count,
        items,
        torch.tensor([item_index], device=device),
        landed,
        _unit_bin(device),
    )

    assert kept.shape == (1, 2, 3)
    assert torch.equal(kept[0], items[0, kept_slots])


def test_place_handles_rows_with_different_counts(device: str) -> None:
    boxes = torch.zeros(2, 3, 6, device=device)
    boxes[1, 0] = torch.tensor(BOX_A)
    count = torch.tensor([0, 1], device=device)
    items = torch.tensor([[[0.3, 0.2, 0.1]], [[0.2, 0.2, 0.2]]], device=device)
    landed = torch.tensor([BOX_A, BOX_B], device=device)

    new_boxes, new_count, _, _ = place_boxes(
        boxes,
        count,
        items,
        torch.tensor([0, 0], device=device),
        landed,
        _unit_bin(device),
    )

    assert new_count.tolist() == [1, 2]
    assert torch.equal(new_boxes[0, 0], landed[0])
    assert torch.equal(new_boxes[1, 0], boxes[1, 0])
    assert torch.equal(new_boxes[1, 1], landed[1])


def test_place_into_a_full_box_list_raises(device: str) -> None:
    boxes = torch.zeros(1, 1, 6, device=device)
    boxes[0, 0] = torch.tensor(BOX_A)
    count = torch.tensor([1], device=device)
    items = torch.tensor([[[0.2, 0.2, 0.2]]], device=device)
    landed = torch.tensor([BOX_B], device=device)

    with pytest.raises(ValueError, match="full"):
        place_boxes(
            boxes,
            count,
            items,
            torch.tensor([0], device=device),
            landed,
            _unit_bin(device),
        )


def test_append_item_fills_the_last_slot(device: str) -> None:
    kept = torch.tensor([[[0.1, 0.1, 0.1], [0.2, 0.2, 0.2]]], device=device)
    arriving = torch.tensor([[0.3, 0.3, 0.3]], device=device)

    items = append_item(kept, arriving)

    assert items.shape == (1, 3, 3)
    assert torch.equal(items[0, :2], kept[0])
    assert torch.equal(items[0, 2], arriving[0])


def test_append_item_to_an_empty_window(device: str) -> None:
    # With k = 1 nothing is kept after a placement.
    kept = torch.zeros(1, 0, 3, device=device)
    arriving = torch.tensor([[0.3, 0.3, 0.3]], device=device)

    items = append_item(kept, arriving)

    assert items.shape == (1, 1, 3)
    assert torch.equal(items[0, 0], arriving[0])
