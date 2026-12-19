"""Truncated rollout and certainty-equivalent search over item order."""

import pytest
import torch
from jaxtyping import Float32, Int64

from binpack3d.env.afterstates import candidate_afterstates
from binpack3d.env.candidates import landed_candidates
from binpack3d.env.environment import BinPackingEnv, Observation
from binpack3d.env.generators import UniformGenerator
from binpack3d.env.placement import append_item
from binpack3d.planning.lookahead import box_lookahead_scores
from binpack3d.policies.factorized import factorized_actions
from binpack3d.policies.placer import PlacerNetwork, placer_actions
from binpack3d.policies.selector import SelectorNetwork
from binpack3d.policy_iteration.value import ValueNetwork


def _constant_value(k: int, m: int, estimate: float, device: str) -> ValueNetwork:
    """Fix the leaf value so that search scores can be computed by hand."""
    torch.manual_seed(0)
    value = ValueNetwork(k, m, width=16, feedforward_width=32).to(device)
    with torch.no_grad():
        value.value_head.weight.zero_()
        value.value_head.bias.fill_(estimate)
    return value


def _unit_bin(
    lengths: list[float], device: str
) -> tuple[Observation, Float32[torch.Tensor, " 3"]]:
    """Full-height, full-width boxes reduce the problem to packing lengths."""
    size = torch.ones(3, device=device)
    boxes = torch.zeros(1, 4, 6, device=device)
    count = torch.zeros(1, dtype=torch.long, device=device)
    items = torch.tensor([[[x, 1.0, 1.0] for x in lengths]], device=device)
    candidates, valid = landed_candidates(boxes, count, items[:, :2], size, 1e-4)
    return Observation(boxes, count, items, candidates, valid), size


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

    def policy(state: Observation) -> Int64[torch.Tensor, " B"]:
        return factorized_actions(selector, placer, state, size)

    # Enumerate each item order separately, then follow just one policy path.
    def score(
        state: Observation, action: Int64[torch.Tensor, " 1"], step: int
    ) -> float:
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

    def first_legal(state: Observation) -> Int64[torch.Tensor, " B"]:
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
