"""Physical packing rules and the transition used for scoring placements."""

import pytest
import torch

from binpack3d.env.afterstates import candidate_afterstates
from binpack3d.env.candidates import landed_candidates, landing_heights
from binpack3d.env.environment import BinPackingEnv
from binpack3d.env.generators import AspectRatioGenerator, UniformGenerator
from binpack3d.policies.random import random_actions


def test_partial_reset_matches_full_candidate_recomputation(device: str) -> None:
    env = BinPackingEnv(
        batch_size=2,
        bin_size=(1.0, 1.0, 1.0),
        max_items=2,
        lookahead=2,
        selection_window=2,
        generator=UniformGenerator(0.1, 0.3),
        device=device,
    )
    # Fill the box list of bin 1 while leaving one packed box in bin 0.
    obs = env.reset()
    obs, _, _ = env.step(obs.valid.long().argmax(1))
    before, _, done = env.step(obs.valid[1:].long().argmax(1), torch.tensor([1]))
    old_candidates = before.candidates.clone()
    old_valid = before.valid.clone()
    obs = env.reset(done)

    assert done.tolist() == [False, True] and not env.done.any()
    assert torch.equal(before.candidates, old_candidates)
    assert torch.equal(before.valid, old_valid)
    assert obs.count.tolist() == [1, 0] and not obs.boxes[1].any()
    assert torch.equal(obs.boxes[0], before.boxes[0])
    assert torch.equal(obs.items[0], before.items[0])
    assert torch.equal(obs.items[1], env.sequences[1])
    assert env.episode_index.tolist() == [0, 1]

    candidates, valid = landed_candidates(
        obs.boxes, obs.count, obs.items, env.bin_size, env.tolerance
    )
    assert torch.equal(obs.candidates, candidates)
    assert torch.equal(obs.valid, valid)
    actions = valid.long().argmax(1)
    after, _, done = env.step(actions)
    bins = torch.arange(2, device=device)
    assert torch.equal(after.boxes[bins, obs.count], candidates[bins, actions])
    assert done.tolist() == [True, False]


def test_packed_boxes_stay_inside_and_do_not_overlap(device: str) -> None:
    env = BinPackingEnv(
        batch_size=4,
        bin_size=(1.2, 0.8, 1.0),
        max_items=16,
        lookahead=3,
        selection_window=2,
        generator=UniformGenerator(0.2, 0.4),
        device=device,
    )
    rng = torch.Generator().manual_seed(0)
    obs = env.reset()
    total_reward = torch.zeros(4, device=device)
    while not env.done.all():
        active = (~env.done).nonzero().flatten()
        obs, reward, _ = env.step(random_actions(obs.subset(active), rng), active)
        total_reward += reward

    margin = env.tolerance / 2
    for b in range(env.batch_size):
        boxes = obs.boxes[b, : int(obs.count[b])]
        lo, hi = boxes[:, :3], boxes[:, 3:]
        assert (lo >= -margin).all() and (hi <= env.bin_size + margin).all()
        assert (hi > lo).all()
        fill = (hi - lo).prod(dim=1).sum() / env.bin_size.prod()
        torch.testing.assert_close(fill, total_reward[b])
        torch.testing.assert_close(fill, env.fill_ratio[b])

        # Each pair must be separated along at least one axis.
        i, j = torch.triu_indices(len(boxes), len(boxes), offset=1, device=device)
        overlap = torch.minimum(hi[i], hi[j]) - torch.maximum(lo[i], lo[j])
        assert (overlap <= margin).any(dim=1).all()

        # At placement time the highest earlier box under the footprint sets z.
        xy = torch.minimum(hi[:, None, :2], hi[None, :, :2]) - torch.maximum(
            lo[:, None, :2], lo[None, :, :2]
        )
        under = (xy > margin).all(dim=-1).tril(diagonal=-1)
        support = torch.where(under, hi[:, 2], 0.0).amax(dim=1)
        torch.testing.assert_close(lo[:, 2], support)


def test_landing_ignores_padding_and_edge_contact(device: str) -> None:
    # The second bin has only the base. Its upper box is stale storage.
    boxes = torch.tensor(
        [[0, 0, 0, 0.4, 0.4, 0.3], [0, 0, 0.3, 0.2, 0.2, 0.7]], device=device
    ).repeat(2, 1, 1)
    count = torch.tensor([2, 1], device=device)
    low = torch.tensor([[0.1, 0.1], [0.2, 0.1], [0.4, 0.1]], device=device).repeat(
        2, 1, 1
    )
    heights = landing_heights(low, low + 0.2, boxes, count, tolerance=1e-4)
    expected = torch.tensor([[0.7, 0.3, 0.0], [0.3, 0.3, 0.0]], device=device)
    torch.testing.assert_close(heights, expected)


def test_afterstates_match_env_step(device: str) -> None:
    env = BinPackingEnv(
        batch_size=2,
        bin_size=(1.2, 0.8, 1.0),
        max_items=8,
        lookahead=3,
        selection_window=2,
        generator=UniformGenerator(0.2, 0.4),
        device=device,
    )
    obs = env.reset()
    # Place the head item in bin 0 and skip it in bin 1.
    bins = torch.arange(2, device=device)
    slots = obs.valid.reshape(2, 2, -1)
    actions = bins * slots.size(-1) + slots[bins, bins].long().argmax(dim=1)
    boxes, count, items, rewards = candidate_afterstates(
        obs, bins, actions, 2, env.bin_size
    )
    assert torch.equal(items[0, :2], obs.items[0, [1, 2]])
    assert torch.equal(items[1, :2], obs.items[1, [0, 2]])
    assert (items[:, -1] == 0).all()

    new_obs, actual_rewards, _ = env.step(actions)
    assert torch.equal(boxes, new_obs.boxes)
    assert torch.equal(count, new_obs.count)
    assert torch.equal(items[:, :-1], new_obs.items[:, :-1])
    torch.testing.assert_close(rewards, actual_rewards)


def test_aspect_ratio_generator_preserves_volume_and_scales_elongation() -> None:
    base = UniformGenerator(0.1, 0.4)
    raw = base.sample(64, torch.Generator().manual_seed(42))
    # Ratios to a fixed axis also check that the transform never rotates a box.
    ratios = raw[:, 1:] / raw[:, :1]
    for beta in (0.0, 0.5, 1.0, 1.5, 1.75):
        gen = AspectRatioGenerator(base, beta)
        items = gen.sample(64, torch.Generator().manual_seed(42))
        torch.testing.assert_close(
            items.prod(dim=1), raw.prod(dim=1), atol=0, rtol=1e-6
        )
        torch.testing.assert_close(items[:, 1:] / items[:, :1], ratios.pow(beta))
        if beta == 1.0:
            assert torch.equal(items, raw)

    for bad_beta in (-0.1, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            AspectRatioGenerator(base, bad_beta)
