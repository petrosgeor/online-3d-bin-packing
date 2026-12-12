"""Which permutations of the packing state should each network respect?"""

import pytest
import torch

from binpack3d.env.candidates import landed_candidates
from binpack3d.env.environment import Observation
from binpack3d.policies.factorized import factorized_actions
from binpack3d.policies.placer import PlacerNetwork, placer_actions
from binpack3d.policies.selector import SelectorNetwork
from binpack3d.policy_iteration.value import ValueNetwork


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


def test_value_depends_on_item_order_only_when_waiting_times_differ(
    device: str,
) -> None:
    boxes, count, items, size = _state(device)
    items[:, -1] = 0  # Afterstate, before arrival.
    swapped = items[:, [1, 0, 2, 3]]
    torch.manual_seed(0)
    for m in (1, 2):
        value = ValueNetwork(4, m, width=16, feedforward_width=32).to(device)
        original = value(boxes, count, items, size)
        reordered = value(boxes, count, swapped, size)
        assert torch.allclose(original, reordered, atol=1e-5) == (m == 2)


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
    items[:, -1] = 0
    value = ValueNetwork(4, 2, width=16, feedforward_width=32).to(device)
    torch.testing.assert_close(
        value(boxes, count, items, size), value(changed, count, items, size)
    )


def test_placer_tracks_active_item_and_scores_candidates_independently(
    device: str,
) -> None:
    boxes, count, items, size = _state(device)
    torch.manual_seed(0)
    placer = PlacerNetwork(4, width=16, feedforward_width=32).to(device)
    # Two placements of the first item, one above the first box and one on the floor.
    low = torch.tensor([[0, 0, 0.4], [0.8, 0, 0]], device=device).expand(2, -1, -1)
    candidates = torch.cat([low, low + items[:, :1]], dim=-1)
    active = torch.zeros(2, dtype=torch.long, device=device)
    valid = torch.ones(2, 2, dtype=torch.bool, device=device)
    scores = placer(boxes, count, items, active, candidates, valid, size)
    swapped = placer(boxes, count, items.flip(1), active + 3, candidates, valid, size)
    torch.testing.assert_close(scores, swapped)
    other_item = placer(boxes, count, items, active + 1, candidates, valid, size)
    assert not torch.allclose(scores, other_item)

    # Removing a competing placement cannot change the remaining logit.
    single = placer(boxes, count, items, active, candidates[:, :1], valid[:, :1], size)
    torch.testing.assert_close(single, scores[:, :1])


def test_factorized_actions_preserve_item_and_placement_indices(device: str) -> None:
    boxes, count, items, size = _state(device)
    candidates, valid = landed_candidates(boxes, count, items[:, :3], size, 1e-4)
    # Bin 0 chooses between slots 0 and 1. Bin 1 has only slot 2 and a
    # shorter list of legal placements, so the batched placer needs padding.
    by_item = valid.view(2, 3, -1)
    by_item[0, 2] = False
    by_item[1, :2] = False
    by_item[1, 2] &= by_item[1, 2].cumsum(0) <= 2
    obs = Observation(boxes, count, items, candidates, valid)
    torch.manual_seed(0)
    selector = SelectorNetwork(4, 3, width=16, feedforward_width=32).to(device)
    placer = PlacerNetwork(4, width=16, feedforward_width=32).to(device)
    actions = factorized_actions(selector, placer, obs, size)

    # Score each bin's legal placements directly, without batched compaction.
    for b in range(2):
        row = slice(b, b + 1)
        feasible = by_item[row].any(dim=2)
        slot = selector(boxes[row], count[row], items[row], feasible, size).argmax(1)
        legal = by_item[b, slot.item()].nonzero().flatten() + slot * by_item.size(2)
        scores = placer(
            boxes[row],
            count[row],
            items[row],
            slot,
            candidates[row, legal],
            valid[row, legal],
            size,
        )
        assert actions[b] == legal[scores.argmax()]


def test_single_item_factorization_matches_placer(device: str) -> None:
    boxes, count, items, size = _state(device)
    candidates, valid = landed_candidates(boxes, count, items[:, :1], size, 1e-4)
    obs = Observation(boxes, count, items, candidates, valid)
    torch.manual_seed(0)
    selector = SelectorNetwork(4, 1, width=16, feedforward_width=32).to(device)
    placer = PlacerNetwork(4, width=16, feedforward_width=32).to(device)
    assert torch.equal(
        factorized_actions(selector, placer, obs, size),
        placer_actions(placer, obs, size),
    )
