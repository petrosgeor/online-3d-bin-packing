"""Consistency between the selector teacher and one-step lookahead."""

import torch

from binpack3d.env.candidates import landed_candidates
from binpack3d.env.environment import Observation
from binpack3d.planning.lookahead import box_lookahead_scores
from binpack3d.policies.placer import PlacerNetwork
from binpack3d.policy_iteration.acting import one_step_item_scores
from binpack3d.policy_iteration.value import ValueNetwork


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
