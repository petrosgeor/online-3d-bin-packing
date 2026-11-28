"""Tests for rollout collection, bootstrapped targets and the value dataset."""

import math

import pytest
import torch
from helpers2d import first_valid_actions

from binpack2d.env.environment import BinPackingEnv
from binpack2d.policy_iteration.collection import (
    Rollout,
    bootstrapped_targets,
    chosen_afterstates,
    collect_rollout,
    value_dataset,
)

NAN = math.nan
HEIGHT = WIDTH = 6
BINS = 4
LOOKAHEAD = 3


def make_env(device: str = "cpu") -> BinPackingEnv:
    """A small seeded environment; every test builds its own copy."""
    return BinPackingEnv(
        batch_size=BINS,
        height=HEIGHT,
        width=WIDTH,
        lookahead=LOOKAHEAD,
        seed=0,
        device=device,
    )


def hand_rollout(reward: list[list[float]], done: list[list[bool]]) -> Rollout:
    """A rollout with the given (S, B) rewards and flags and recognisable grids.

    Cell (0, 0) of grid ``[s, b]`` holds ``s * B + b``, so a kept row can be
    identified after flattening.
    """
    S, B = len(reward), len(reward[0])
    grid = torch.zeros(S, B, 2, 2, dtype=torch.uint8)
    grid[:, :, 0, 0] = torch.arange(S * B, dtype=torch.uint8).view(S, B)
    return Rollout(
        grid=grid,
        items=torch.zeros(S, B, 2, 2, dtype=torch.int64),
        reward=torch.tensor(reward, dtype=torch.float32),
        done=torch.tensor(done, dtype=torch.bool),
    )


# One bin, S = 5: the episode ends at step 1, a second one is cut at the end.
CHAIN_REWARD = torch.tensor([0.3, 0.2, 0.4, 0.1, 0.2]).view(5, 1)
CHAIN_DONE = torch.tensor([False, True, False, False, False]).view(5, 1)


def test_rollout_shapes_dtypes_and_storage_device(device):
    """Fields have the documented shapes and dtypes and live on the CPU."""
    S = 7
    rollout = collect_rollout(make_env(device), first_valid_actions, S)
    assert rollout.grid.shape == (S, BINS, HEIGHT, WIDTH)
    assert rollout.items.shape == (S, BINS, LOOKAHEAD, 2)
    assert rollout.reward.shape == rollout.done.shape == (S, BINS)
    assert rollout.grid.dtype == torch.uint8
    assert rollout.items.dtype == torch.int64
    assert rollout.reward.dtype == torch.float32
    assert rollout.done.dtype == torch.bool
    for field in (rollout.grid, rollout.items, rollout.reward, rollout.done):
        assert field.device.type == "cpu"


def test_stored_afterstate_is_the_grid_after_the_step(device):
    """Replaying the same env by hand gives the recorded grids and rewards."""
    S = 12  # long enough for some bins to finish and restart
    rollout = collect_rollout(make_env(device), first_valid_actions, S)

    env = make_env(device)
    obs = env.reset()
    for s in range(S):
        actions = first_valid_actions(obs)
        grid_after, items_after = chosen_afterstates(obs, actions)
        new_obs, reward, done = env.step(actions)
        assert torch.equal(rollout.grid[s], new_obs.grid.cpu())
        assert torch.equal(rollout.grid[s], grid_after.cpu())
        assert torch.equal(rollout.items[s], items_after.cpu())
        assert torch.equal(rollout.reward[s], reward.cpu())
        assert torch.equal(rollout.done[s], done.cpu())
        obs = env.reset(done)
    assert rollout.done.any()  # the replay did cross an episode boundary


def test_targets_are_nan_for_the_cut_episode_without_last_value():
    """With a NaN last_value only the rows of finished episodes are defined."""
    target = bootstrapped_targets(CHAIN_REWARD, CHAIN_DONE, torch.tensor([NAN]))
    expected = torch.tensor([0.2, 0.0, NAN, NAN, NAN]).view(5, 1)
    assert torch.equal(target.isnan(), expected.isnan())
    assert torch.equal(target[:2], expected[:2])


def test_targets_of_the_cut_episode_use_last_value():
    """A cut episode gets its recorded rewards plus last_value."""
    target = bootstrapped_targets(CHAIN_REWARD, CHAIN_DONE, torch.tensor([0.25]))
    expected = torch.tensor([0.2, 0.0, 0.55, 0.45, 0.25]).view(5, 1)
    assert torch.allclose(target, expected)


def test_targets_of_a_longer_rollout_agree_with_a_shorter_one():
    """Cutting a rollout and bootstrapping with the true remainder changes nothing."""
    S, extra = 5, 40  # a 6x6 bin holds at most 36 items, so episodes end within 40
    long = collect_rollout(make_env(), first_valid_actions, S + extra)
    long_target = bootstrapped_targets(long.reward, long.done, torch.full((BINS,), NAN))
    # Every episode running at step S - 1 finished inside the long rollout.
    assert not long_target[:S].isnan().any()
    # Some bin is cut at step S - 1, so last_value is really used below.
    assert (~long.done[S - 1]).any()

    short_target = bootstrapped_targets(
        long.reward[:S], long.done[:S], last_value=long_target[S - 1]
    )
    assert torch.allclose(short_target, long_target[:S])


def test_value_dataset_drops_one_row_per_cut_bin():
    """N is S * B minus the bins whose last row is not done; fields line up."""
    S = 7
    rollout = collect_rollout(make_env(), first_valid_actions, S)
    cut_bins = int((~rollout.done[-1]).sum())
    data = value_dataset(rollout, torch.zeros(BINS))
    N = S * BINS - cut_bins
    assert data.grid.shape == (N, HEIGHT, WIDTH)
    assert data.items.shape == (N, LOOKAHEAD, 2)
    assert data.target.shape == (N,)
    assert not data.target.isnan().any()


def test_value_dataset_rejects_nan_last_value_for_a_cut_bin():
    """A NaN last_value is an error when some bin is cut, and fine otherwise."""
    cut = hand_rollout([[0.1, 0.3], [0.2, 0.3]], [[False, False], [False, True]])
    with pytest.raises(ValueError, match="NaN"):
        value_dataset(cut, torch.tensor([NAN, NAN]))
    # Bin 1 is not cut, so only bin 0's last_value matters.
    data = value_dataset(cut, torch.tensor([0.5, NAN]))
    assert data.target.shape == (3,)


def test_value_dataset_keeps_the_last_row_of_a_finished_bin():
    """Bin 0 is cut and loses its last row; bin 1 ends on its last step."""
    rollout = hand_rollout(
        [[0.1, 0.3], [0.2, 0.3], [0.4, 0.3]],
        [[False, False], [False, False], [False, True]],
    )
    data = value_dataset(rollout, torch.tensor([0.5, 0.0]))
    assert data.target.shape == (5,)

    # Rows are identified by the id written in grid cell (0, 0): s * B + b.
    ids = data.grid[:, 0, 0].long()
    assert sorted(ids.tolist()) == [0, 1, 2, 3, 5]  # row (2, 0), id 4, is dropped
    target_of = dict(zip(ids.tolist(), data.target.tolist(), strict=True))
    expected = {0: 1.1, 1: 0.6, 2: 0.9, 3: 0.3, 5: 0.0}
    for row_id, value in expected.items():
        assert target_of[row_id] == pytest.approx(value)


def test_collect_rollout_rejects_fewer_than_one_step():
    """steps_per_bin must be at least 1."""
    with pytest.raises(ValueError, match="steps_per_bin"):
        collect_rollout(make_env(), first_valid_actions, 0)
