"""Permutation symmetries of the item selector."""

import pytest
import torch

from binpack3d.policies.selector import SelectorNetwork


def _state(
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Two bins with two and one packed boxes, each with four visible items."""
    size = torch.tensor([1.2, 0.8, 2.0], device=device)
    boxes = torch.zeros((2, 3, 6), device=device)
    boxes[:, 0, 3:] = torch.tensor([0.3, 0.2, 0.4], device=device)
    boxes[0, 1] = torch.tensor([0.3, 0, 0, 0.6, 0.4, 0.2], device=device)
    count = torch.tensor([2, 1], device=device)
    items = torch.tensor(
        [
            [[0.3, 0.4, 0.2], [0.2, 0.2, 0.3], [0.4, 0.1, 0.2], [0.1, 0.3, 0.4]],
            [[0.2, 0.1, 0.4], [0.3, 0.3, 0.2], [0.2, 0.4, 0.1], [0.4, 0.2, 0.3]],
        ],
        device=device,
    )
    return boxes, count, items, size


@pytest.mark.parametrize("m", [2, 4])
def test_selector_scores_follow_the_selectable_items(device: str, m: int) -> None:
    boxes, count, items, size = _state(device)
    torch.manual_seed(0)
    selector = SelectorNetwork(4, m, width=16, feedforward_width=32).to(device)
    feasible = torch.ones((2, m), dtype=torch.bool, device=device)
    scores = selector(boxes, count, items, feasible, size)
    assert scores.isfinite().all()

    # Changing eligibility must leave all other scores alone.
    feasible[0, 0] = False
    masked = scores.masked_fill(~feasible, -torch.inf)
    permuted = items.clone()
    permuted[:, :m] = items[:, :m].flip(1)
    actual = selector(boxes, count, permuted, feasible.flip(1), size)
    torch.testing.assert_close(actual, masked.flip(1))

    if m == 2:
        # Swapping the two waiting items changes which one becomes available first.
        later = selector(boxes, count, items[:, [0, 1, 3, 2]], feasible, size)
        assert not torch.allclose(later, masked)


def test_packed_box_order_and_padding_do_not_affect_scores(device: str) -> None:
    boxes, count, items, size = _state(device)
    changed = boxes.clone()
    changed[0, :2] = boxes[0, [1, 0]]
    changed[1, 1:] = 7  # Padding inside and beyond the batch's largest count.
    torch.manual_seed(0)
    selector = SelectorNetwork(4, 2, width=16, feedforward_width=32).to(device)
    feasible = torch.ones(2, 2, dtype=torch.bool, device=device)
    torch.testing.assert_close(
        selector(boxes, count, items, feasible, size),
        selector(changed, count, items, feasible, size),
    )
