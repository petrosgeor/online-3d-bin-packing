"""Tests for building the afterstates of (bin, candidate) pairs."""

import pytest
import torch
from helpers3d import random_valid_actions

from binpack3d.env.afterstates import candidate_afterstates
from binpack3d.env.environment import BinPackingEnv, Observation
from binpack3d.env.generators import UniformGenerator
from binpack3d.env.indexing import candidate_parts_from_index

BINS = 4
MAX_ITEMS = 8
LOOKAHEAD = 3
WINDOW = 2
BIN_SIZE = (1.2, 0.8, 1.0)


def played_env(device: str = "cpu") -> tuple[BinPackingEnv, Observation]:
    """A small seeded environment in which every bin already holds three boxes."""
    env = BinPackingEnv(
        batch_size=BINS,
        bin_size=BIN_SIZE,
        max_items=MAX_ITEMS,
        lookahead=LOOKAHEAD,
        selection_window=WINDOW,
        generator=UniformGenerator(min_size=0.1, max_size=0.4),
        seed=0,
        device=device,
    )
    rng = torch.Generator().manual_seed(0)
    obs = env.reset()
    for _ in range(3):
        obs, _, _ = env.step(random_valid_actions(obs.valid, rng))
    assert not env.done.any()
    return env, obs


def test_one_pair_per_bin_is_what_the_environment_does(device: str) -> None:
    env, obs = played_env(device)
    actions = random_valid_actions(obs.valid, torch.Generator().manual_seed(1))
    every_bin = torch.arange(BINS, device=actions.device)

    boxes_after, count_after, items_after, reward = candidate_afterstates(
        obs, every_bin, actions, env.selection_window, env.bin_size
    )
    new_obs, step_reward, _ = env.step(actions)

    assert torch.equal(boxes_after, new_obs.boxes)
    assert torch.equal(count_after, new_obs.count)
    assert torch.equal(reward, step_reward)
    # The k - 1 kept items are the same. The last slot is not: the environment
    # shows the arriving item there, the afterstate does not know it.
    assert torch.equal(items_after[:, :-1], new_obs.items[:, :-1])
    assert (items_after[:, -1] == 0).all()
    assert (new_obs.items[:, -1] != 0).all()


def test_every_valid_pair_starts_from_its_own_bin(device: str) -> None:
    env, obs = played_env(device)
    pairs = obs.valid.nonzero()
    bin_index, candidate_index = pairs[:, 0], pairs[:, 1]
    N = len(pairs)
    # Every bin has several valid candidates, so every bin is repeated.
    assert (obs.valid.sum(dim=1) > 1).all()

    boxes_after, count_after, items_after, reward = candidate_afterstates(
        obs, bin_index, candidate_index, env.selection_window, env.bin_size
    )

    assert boxes_after.shape == (N, MAX_ITEMS, 6)
    assert count_after.shape == (N,)
    assert items_after.shape == (N, LOOKAHEAD, 3)
    assert reward.shape == (N,)

    item_index, _, _, _ = candidate_parts_from_index(candidate_index, WINDOW, MAX_ITEMS)
    for n in range(N):
        b, c = int(bin_index[n]), int(candidate_index[n])
        count = int(obs.count[b])
        landed = obs.candidates[b, c]

        # The bin's boxes, then the landed box of this candidate, then padding.
        assert torch.equal(boxes_after[n, :count], obs.boxes[b, :count])
        assert torch.equal(boxes_after[n, count], landed)
        assert (boxes_after[n, count + 1 :] == 0).all()
        assert count_after[n] == count + 1

        # The bin's items without the chosen one, then the unknown item.
        others = [j for j in range(LOOKAHEAD) if j != int(item_index[n])]
        assert torch.equal(items_after[n, :-1], obs.items[b, others])
        assert (items_after[n, -1] == 0).all()

        volume = (landed[3:] - landed[:3]).prod()
        assert torch.isclose(reward[n], volume / env.bin_size.prod())


def test_the_observation_is_not_modified(device: str) -> None:
    env, obs = played_env(device)
    pairs = obs.valid.nonzero()
    boxes, count, items = obs.boxes.clone(), obs.count.clone(), obs.items.clone()
    candidates = obs.candidates.clone()

    candidate_afterstates(
        obs, pairs[:, 0], pairs[:, 1], env.selection_window, env.bin_size
    )

    assert torch.equal(obs.boxes, boxes)
    assert torch.equal(obs.count, count)
    assert torch.equal(obs.items, items)
    assert torch.equal(obs.candidates, candidates)


def test_a_pair_the_mask_does_not_allow_raises(device: str) -> None:
    env, obs = played_env(device)
    pairs = obs.valid.nonzero()
    bin_index, candidate_index = pairs[:, 0].clone(), pairs[:, 1].clone()
    # Replace the first pair of bin 2 with a candidate its mask does not allow.
    n = int((bin_index == 2).int().argmax())
    candidate_index[n] = (~obs.valid[2]).int().argmax()

    with pytest.raises(ValueError, match=r"not valid for bins \[2\]"):
        candidate_afterstates(
            obs, bin_index, candidate_index, env.selection_window, env.bin_size
        )


def test_no_pairs_give_no_afterstates(device: str) -> None:
    env, obs = played_env(device)
    none = torch.zeros(0, dtype=torch.int64, device=obs.boxes.device)

    boxes_after, count_after, items_after, reward = candidate_afterstates(
        obs, none, none, env.selection_window, env.bin_size
    )

    assert boxes_after.shape == (0, MAX_ITEMS, 6)
    assert count_after.shape == (0,)
    assert items_after.shape == (0, LOOKAHEAD, 3)
    assert reward.shape == (0,)
