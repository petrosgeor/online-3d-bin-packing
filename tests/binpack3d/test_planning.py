"""Truncated rollout and certainty-equivalent search over item order."""

import pytest
import torch

from binpack3d.env.afterstates import candidate_afterstates
from binpack3d.env.candidates import landed_candidates
from binpack3d.env.environment import BinPackingEnv, Observation
from binpack3d.env.generators import ConstantGenerator, UniformGenerator
from binpack3d.env.indexing import candidate_parts_from_index
from binpack3d.env.placement import append_item
from binpack3d.planning.lookahead import box_lookahead_actions, box_lookahead_scores
from binpack3d.planning.rollout import rollout_scores, rollout_values
from binpack3d.policies.factorized import factorized_actions
from binpack3d.policies.placer import PlacerNetwork, placer_actions
from binpack3d.policies.selector import SelectorNetwork
from binpack3d.policy_iteration.acting import (
    greedy_actions,
    one_step_item_scores,
    one_step_scores,
)
from binpack3d.policy_iteration.value import ValueNetwork


def test_pruning_preserves_rollout_scores_for_retained_actions(device: str) -> None:
    env = BinPackingEnv(
        batch_size=2,
        bin_size=(1.2, 0.8, 1.0),
        max_items=8,
        lookahead=3,
        generator=UniformGenerator(0.15, 0.35),
        device=device,
    )
    obs = env.reset()
    torch.manual_seed(0)
    value = ValueNetwork(3, 1, width=16, feedforward_width=32).to(device)

    def greedy(state: Observation) -> torch.Tensor:
        return greedy_actions(one_step_scores(value, state, 1, env.bin_size, 64))

    def rollout(depth: int, top_k: int | None = None) -> torch.Tensor:
        return rollout_scores(
            value,
            greedy,
            obs,
            1,
            env.bin_size,
            env.tolerance,
            env.generator,
            depth=depth,
            num_samples=2,
            rng=torch.Generator().manual_seed(7),
            score_chunk=64,
            rollout_chunk=3,
            top_k=top_k,
        )

    one_step = one_step_scores(value, obs, 1, env.bin_size, 64)
    torch.testing.assert_close(rollout(0), one_step)
    # The same imagined arrivals must be used regardless of how many roots survive.
    full = rollout(2)
    pruned = rollout(2, top_k=2)
    keep = torch.zeros_like(obs.valid).scatter_(1, one_step.topk(2).indices, True)
    assert torch.equal(full.isfinite(), obs.valid)
    torch.testing.assert_close(pruned, full.masked_fill(~keep, -torch.inf))


def _constant_value(k: int, m: int, estimate: float, device: str) -> ValueNetwork:
    """Fix the leaf value so that search scores can be computed by hand."""
    torch.manual_seed(0)
    value = ValueNetwork(k, m, width=16, feedforward_width=32).to(device)
    with torch.no_grad():
        value.value_head.weight.zero_()
        value.value_head.bias.fill_(estimate)
    return value


def test_rollout_stops_before_adding_a_terminal_leaf_value(device: str) -> None:
    # Only one cube fits. Depth zero bootstraps, depth one discovers termination.
    env = BinPackingEnv(
        batch_size=1,
        bin_size=(1.0, 1.0, 1.0),
        max_items=4,
        lookahead=2,
        generator=ConstantGenerator((0.7, 0.7, 0.7)),
        device=device,
    )
    obs = env.reset()
    value = _constant_value(2, 1, 10.0, device)

    def unreachable(state: Observation) -> torch.Tensor:
        raise AssertionError("a terminal state has no action")

    for depth, expected in [(0, 0.7**3 + 10), (1, 0.7**3)]:
        scores = rollout_scores(
            value,
            unreachable,
            obs,
            1,
            env.bin_size,
            env.tolerance,
            env.generator,
            depth=depth,
            num_samples=1,
            rng=torch.Generator().manual_seed(0),
            score_chunk=64,
        )
        torch.testing.assert_close(
            scores[obs.valid], torch.full_like(scores[obs.valid], expected)
        )


def test_rollout_keeps_arrivals_and_returns_aligned_after_termination(
    device: str,
) -> None:
    # Full-width, full-height boxes. Each row starts with one box already packed.
    size = torch.ones(3, device=device)
    boxes = torch.zeros(3, 4, 6, device=device)
    boxes[:, 0, 3:] = torch.tensor(
        [[0.2, 1, 1], [0.6, 1, 1], [0.3, 1, 1]], device=device
    )
    count = torch.ones(3, dtype=torch.long, device=device)
    items = torch.zeros(3, 1, 3, device=device)
    arrivals = torch.ones(3, 2, 3, device=device)
    arrivals[:, :, 0] = torch.tensor(
        [[0.9, 0.1], [0.3, 0.4], [0.3, 0.2]], device=device
    )
    value = _constant_value(1, 1, 0.125, device)

    def first_legal(obs: Observation) -> torch.Tensor:
        return obs.valid.long().argmax(dim=1)

    returns = rollout_values(
        value, first_legal, boxes, count, items, arrivals, 1, size, 1e-4, score_chunk=2
    )
    # The rows fit zero, one and two arrivals. Only the last gets a leaf value.
    torch.testing.assert_close(
        returns, returns.new_tensor([0.0, 0.3, 0.3 + 0.2 + 0.125])
    )


def _unit_bin(lengths: list[float], device: str) -> tuple[Observation, torch.Tensor]:
    """Full-height, full-width boxes reduce the problem to packing lengths."""
    size = torch.ones(3, device=device)
    boxes = torch.zeros(1, 4, 6, device=device)
    count = torch.zeros(1, dtype=torch.long, device=device)
    items = torch.tensor([[[x, 1.0, 1.0] for x in lengths]], device=device)
    candidates, valid = landed_candidates(boxes, count, items[:, :2], size, 1e-4)
    return Observation(boxes, count, items, candidates, valid), size


def test_depth_one_matches_item_scores_and_proposals(device: str) -> None:
    # Both items fit in the empty bin. Only the smaller one fits in the second.
    size = torch.ones(3, device=device)
    boxes = torch.zeros(2, 4, 6, device=device)
    boxes[1, 0, 3:] = torch.tensor([0.6, 1, 1], device=device)
    count = torch.tensor([0, 1], device=device)
    items = torch.tensor([[0.5, 1, 1], [0.3, 1, 1]], device=device).repeat(2, 1, 1)
    candidates, valid = landed_candidates(boxes, count, items, size, 1e-4)
    obs = Observation(boxes, count, items, candidates, valid)
    torch.manual_seed(0)
    value = ValueNetwork(2, 2, width=16, feedforward_width=32).to(device)
    placer = PlacerNetwork(2, width=16, feedforward_width=32).to(device)

    scores, proposals = one_step_item_scores(value, placer, obs, 2, size, chunk_size=2)
    expected, roots = box_lookahead_scores(
        value, placer, obs, 2, size, 1e-4, size * 0.25, depth=1, score_chunk=8
    )
    torch.testing.assert_close(scores, expected)
    assert torch.equal(proposals, roots)
    assert scores[1, 0] == -torch.inf and proposals[1, 0] == -1


def test_lookahead_can_change_the_greedy_decision(device: str) -> None:
    # Only the first two are selectable. 0.55 + 0.35 loses to 0.35 + 0.65.
    obs, size = _unit_bin([0.55, 0.35, 0.65], device)
    value = _constant_value(3, 2, 0.0, device)
    placer = PlacerNetwork(3, width=16, feedforward_width=32).to(device)

    def chosen_slot(depth: int) -> int:
        action = box_lookahead_actions(
            value,
            placer,
            obs,
            2,
            size,
            1e-4,
            size * 0.25,
            depth,
            score_chunk=8,
        )
        return int(candidate_parts_from_index(action, 2, 4)[0].item())

    assert chosen_slot(1) == 0
    assert chosen_slot(2) == 1


@pytest.mark.parametrize(("depth", "horizon"), [(3, 0), (2, 1), (1, 2)])
@torch.no_grad()
def test_batched_search_matches_individual_branches(
    device: str, depth: int, horizon: int
) -> None:
    env = BinPackingEnv(
        batch_size=2,
        bin_size=(1.0, 1.0, 1.0),
        max_items=6,
        lookahead=2,
        selection_window=2,
        generator=UniformGenerator(0.15, 0.35),
        device=device,
    )
    obs = env.reset()
    size = env.bin_size
    mean = size * 0.25
    torch.manual_seed(0)
    value = ValueNetwork(2, 2, width=16, feedforward_width=32).to(device)
    placer = PlacerNetwork(2, width=16, feedforward_width=32).to(device)
    selector = SelectorNetwork(2, 2, width=16, feedforward_width=32).to(device)

    def policy(state: Observation) -> torch.Tensor:
        return factorized_actions(selector, placer, state, size)

    # Enumerate each item order separately, then follow just one policy path.
    def score(state: Observation, action: torch.Tensor, step: int) -> float:
        boxes, count, items, reward = candidate_afterstates(
            state, torch.zeros_like(action), action, 2, size
        )
        if step == depth + horizon:
            return float(reward + value(boxes, count, items, size))
        window = append_item(items[:, :-1], mean[None])
        candidates, valid = landed_candidates(boxes, count, window, size, env.tolerance)
        if not valid.any():
            return float(reward)
        child = Observation(boxes, count, window, candidates, valid)
        if step >= depth:
            return float(reward) + score(child, policy(child), step + 1)
        slots = valid.reshape(2, -1).any(1).nonzero().flatten().tolist()
        return float(reward) + max(
            score(child, placer_actions(placer, child, size, i, 2), step + 1)
            for i in slots
        )

    scores, roots = box_lookahead_scores(
        value,
        placer,
        obs,
        2,
        size,
        env.tolerance,
        mean,
        depth=depth,
        score_chunk=5,
        search_chunk=3,
        base_policy=policy if horizon else None,
        rollout_horizon=horizon,
    )
    for b in range(2):
        single = obs.subset(torch.tensor([b], device=device))
        actions = [placer_actions(placer, single, size, i, 2) for i in range(2)]
        expected = [score(single, action, 1) for action in actions]
        torch.testing.assert_close(
            scores[b], scores.new_tensor(expected), atol=1e-5, rtol=1e-5
        )
        assert torch.equal(roots[b], torch.cat(actions))


def test_rollout_precedes_maximization_over_second_boxes(device: str) -> None:
    obs, size = _unit_bin([0.2, 0.55], device)
    mean = torch.tensor([0.3, 1, 1], device=device)
    value = _constant_value(2, 2, 0.125, device)
    placer = PlacerNetwork(2, width=16, feedforward_width=32).to(device)

    def first_legal(state: Observation) -> torch.Tensor:
        return state.valid.long().argmax(dim=1)

    scores, _ = box_lookahead_scores(
        value,
        placer,
        obs,
        2,
        size,
        1e-4,
        mean,
        depth=2,
        score_chunk=8,
        search_chunk=1,
        base_policy=first_legal,
        rollout_horizon=1,
    )
    # After 0.2 the larger second box (0.55) ends at 0.75. Choosing 0.3
    # instead leaves room for another 0.3 and reaches the value estimate.
    expected = [[0.2 + 0.3 + 0.3 + 0.125, 0.55 + 0.3]]
    torch.testing.assert_close(scores, scores.new_tensor(expected))


def test_dead_branch_keeps_its_reward_while_other_branches_continue(
    device: str,
) -> None:
    # Choosing 0.8 leaves no room. Choosing 0.4 leaves room for the mean arrival.
    obs, size = _unit_bin([0.8, 0.4], device)
    mean = torch.tensor([0.6, 1, 1], device=device)
    value = _constant_value(2, 2, 10.0, device)
    placer = PlacerNetwork(2, width=16, feedforward_width=32).to(device)
    scores, _ = box_lookahead_scores(
        value,
        placer,
        obs,
        2,
        size,
        1e-4,
        mean,
        depth=2,
        score_chunk=8,
    )
    torch.testing.assert_close(scores, scores.new_tensor([[0.8, 0.4 + 0.6 + 10]]))
