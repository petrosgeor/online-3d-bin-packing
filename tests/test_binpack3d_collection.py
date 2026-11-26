"""Tests for rollout collection, bootstrapped targets and the value dataset."""

import math

import pytest
import torch
from helpers3d import first_valid_actions, random_valid_actions

from binpack3d.collection import (
    Rollout,
    bootstrapped_targets,
    chosen_afterstates,
    collect_rollout,
    value_dataset,
)
from binpack3d.env import BinPackingEnv
from binpack3d.generators import UniformGenerator
from binpack3d.indexing import candidate_parts_from_index

NAN = math.nan
BINS = 4
MAX_ITEMS = 8
LOOKAHEAD = 3
WINDOW = 2


def make_env(device: str = "cpu") -> BinPackingEnv:
    """A small seeded environment; every test builds its own copy."""
    return BinPackingEnv(
        batch_size=BINS,
        bin_size=(1.0, 1.0, 1.0),
        max_items=MAX_ITEMS,
        lookahead=LOOKAHEAD,
        selection_window=WINDOW,
        generator=UniformGenerator(min_size=0.1, max_size=0.4),
        seed=0,
        device=device,
    )


# --- chosen_afterstates --------------------------------------------------------


def test_afterstate_is_the_next_state_without_the_arriving_item(device: str) -> None:
    env = make_env(device)
    obs = env.reset()
    actions = random_valid_actions(obs.valid, torch.Generator().manual_seed(0))

    boxes_after, count_after, items_after = chosen_afterstates(
        obs, actions, env.selection_window, env.bin_size
    )
    new_obs, _, _ = env.step(actions)

    # The boxes are the ones the environment has after the step.
    assert torch.equal(boxes_after, new_obs.boxes)
    assert torch.equal(count_after, new_obs.count)
    # The k - 1 kept items are the same. The last slot is not: the environment
    # shows the arriving item there, the afterstate does not know it.
    assert torch.equal(items_after[:, :-1], new_obs.items[:, :-1])
    assert (items_after[:, -1] == 0).all()
    assert (new_obs.items[:, -1] != 0).all()


def test_afterstate_drops_the_chosen_item(device: str) -> None:
    env = make_env(device)
    obs = env.reset()
    # Bin 0 may only choose the second visible item; the others choose freely.
    valid = obs.valid.clone()
    valid[0, : env.num_candidates // WINDOW] = False
    actions = random_valid_actions(valid, torch.Generator().manual_seed(0))
    item_index, _, _, _ = candidate_parts_from_index(actions, WINDOW, MAX_ITEMS)
    assert item_index[0] == 1

    _, _, items_after = chosen_afterstates(
        obs, actions, env.selection_window, env.bin_size
    )

    assert items_after.shape == (BINS, LOOKAHEAD, 3)
    for b in range(BINS):
        others = [j for j in range(LOOKAHEAD) if j != int(item_index[b])]
        assert torch.equal(items_after[b, :-1], obs.items[b, others])


def test_afterstate_does_not_modify_the_observation(device: str) -> None:
    env = make_env(device)
    obs = env.reset()
    actions = random_valid_actions(obs.valid, torch.Generator().manual_seed(0))
    boxes, count, items = obs.boxes.clone(), obs.count.clone(), obs.items.clone()

    chosen_afterstates(obs, actions, env.selection_window, env.bin_size)

    assert torch.equal(obs.boxes, boxes)
    assert torch.equal(obs.count, count)
    assert torch.equal(obs.items, items)


def test_afterstate_of_an_invalid_candidate_raises(device: str) -> None:
    env = make_env(device)
    obs = env.reset()
    actions = random_valid_actions(obs.valid, torch.Generator().manual_seed(0))
    # Give bin 2 a candidate that its mask does not allow.
    actions[2] = (~obs.valid[2]).int().argmax()

    with pytest.raises(ValueError, match=r"not valid for bins \[2\]"):
        chosen_afterstates(obs, actions, env.selection_window, env.bin_size)


# --- collect_rollout -----------------------------------------------------------


def test_rollout_shapes_dtypes_and_storage_device(device: str) -> None:
    S = 7
    rollout = collect_rollout(make_env(device), first_valid_actions, S)
    assert rollout.boxes.shape == (S, BINS, MAX_ITEMS, 6)
    assert rollout.count.shape == (S, BINS)
    assert rollout.items.shape == (S, BINS, LOOKAHEAD, 3)
    assert rollout.reward.shape == rollout.done.shape == (S, BINS)
    assert rollout.boxes.dtype == torch.float32
    assert rollout.count.dtype == torch.int64
    assert rollout.items.dtype == torch.float32
    assert rollout.reward.dtype == torch.float32
    assert rollout.done.dtype == torch.bool
    fields = (
        rollout.boxes,
        rollout.count,
        rollout.items,
        rollout.reward,
        rollout.done,
    )
    for field in fields:
        assert field.device.type == "cpu"


def test_rollout_is_what_a_replay_by_hand_records(device: str) -> None:
    # A bin is done after MAX_ITEMS placements at the latest, so 12 steps
    # cross an episode boundary in every bin.
    S = 12
    rollout = collect_rollout(make_env(device), first_valid_actions, S)

    env = make_env(device)
    obs = env.reset()
    for s in range(S):
        actions = first_valid_actions(obs)
        boxes_after, count_after, items_after = chosen_afterstates(
            obs, actions, env.selection_window, env.bin_size
        )
        new_obs, reward, done = env.step(actions)
        assert torch.equal(rollout.boxes[s], new_obs.boxes.cpu())
        assert torch.equal(rollout.boxes[s], boxes_after.cpu())
        assert torch.equal(rollout.count[s], count_after.cpu())
        assert torch.equal(rollout.items[s], items_after.cpu())
        assert torch.equal(rollout.reward[s], reward.cpu())
        assert torch.equal(rollout.done[s], done.cpu())
        obs = env.reset(done)
    assert rollout.done.any(dim=0).all()


def test_a_finished_bin_restarts_at_the_next_step(device: str) -> None:
    S = 12
    rollout = collect_rollout(make_env(device), first_valid_actions, S)
    # The row after a done row is the first placement of a new episode.
    ended = rollout.done[:-1]
    assert ended.any()
    assert (rollout.count[1:][ended] == 1).all()
    # Every other row adds one box to the bin of the row before it.
    growth = rollout.count[1:] - rollout.count[:-1]
    assert (growth[~ended] == 1).all()


def test_collect_rollout_rejects_fewer_than_one_step() -> None:
    with pytest.raises(ValueError, match="steps_per_bin"):
        collect_rollout(make_env(), first_valid_actions, 0)


# --- bootstrapped_targets ------------------------------------------------------

# One bin, S = 5: the episode ends at step 1, a second one is cut at the end.
CHAIN_REWARD = torch.tensor([0.3, 0.2, 0.4, 0.1, 0.2]).view(5, 1)
CHAIN_DONE = torch.tensor([False, True, False, False, False]).view(5, 1)


def test_targets_are_nan_for_the_cut_episode_without_last_value() -> None:
    target = bootstrapped_targets(CHAIN_REWARD, CHAIN_DONE, torch.tensor([NAN]))
    # Only the rows of the finished episode are defined.
    expected = torch.tensor([0.2, 0.0, NAN, NAN, NAN]).view(5, 1)
    assert torch.equal(target.isnan(), expected.isnan())
    assert torch.equal(target[:2], expected[:2])


def test_targets_of_the_cut_episode_use_last_value() -> None:
    target = bootstrapped_targets(CHAIN_REWARD, CHAIN_DONE, torch.tensor([0.25]))
    # The cut episode gets its recorded rewards plus last_value.
    expected = torch.tensor([0.2, 0.0, 0.55, 0.45, 0.25]).view(5, 1)
    assert torch.allclose(target, expected)


def test_targets_of_two_bins_are_independent() -> None:
    # Bin 0 is the chain above. Bin 1 ends at step 3 and is cut after one step.
    other_reward = torch.tensor([0.1, 0.1, 0.2, 0.3, 0.5]).view(5, 1)
    other_done = torch.tensor([False, False, False, True, False]).view(5, 1)
    reward = torch.cat([CHAIN_REWARD, other_reward], dim=1)
    done = torch.cat([CHAIN_DONE, other_done], dim=1)

    target = bootstrapped_targets(reward, done, torch.tensor([0.25, 0.7]))

    assert target.shape == (5, 2)
    expected_chain = torch.tensor([0.2, 0.0, 0.55, 0.45, 0.25])
    expected_other = torch.tensor([0.6, 0.5, 0.3, 0.0, 0.7])
    assert torch.allclose(target[:, 0], expected_chain)
    assert torch.allclose(target[:, 1], expected_other)


def test_reward_plus_target_at_the_first_step_is_the_fill_of_the_episode() -> None:
    S = 12  # every bin finishes its first episode: MAX_ITEMS is 8
    rollout = collect_rollout(make_env(), first_valid_actions, S)
    target = bootstrapped_targets(
        rollout.reward, rollout.done, torch.full((BINS,), NAN)
    )
    for b in range(BINS):
        # The first episode of bin b ends at its first done row.
        end = int(rollout.done[:, b].int().argmax())
        boxes = rollout.boxes[end, b]  # all boxes of the finished episode
        fill = (boxes[:, 3:] - boxes[:, :3]).prod(dim=1).sum()  # the bin volume is 1
        assert rollout.reward[0, b] + target[0, b] == pytest.approx(float(fill))


def test_targets_of_a_longer_rollout_agree_with_a_shorter_one() -> None:
    S, extra = 5, 10  # an episode has at most MAX_ITEMS = 8 placements
    long = collect_rollout(make_env(), first_valid_actions, S + extra)
    long_target = bootstrapped_targets(long.reward, long.done, torch.full((BINS,), NAN))
    # Every episode running at step S - 1 finished inside the long rollout.
    assert not long_target[:S].isnan().any()
    # Some bin is cut at step S - 1, so last_value is really used below.
    assert (~long.done[S - 1]).any()

    # Cutting the rollout and starting from the true remainder changes nothing.
    short_target = bootstrapped_targets(
        long.reward[:S], long.done[:S], last_value=long_target[S - 1]
    )
    assert torch.allclose(short_target, long_target[:S])


# --- value_dataset -------------------------------------------------------------


def hand_rollout(reward: list[list[float]], done: list[list[bool]]) -> Rollout:
    """A rollout with the given (S, B) rewards and flags and recognisable rows.

    ``count[s, b]`` holds ``s * B + b``, so a kept row can be identified after
    flattening. The boxes and items are zeros.
    """
    S, B = len(reward), len(reward[0])
    return Rollout(
        boxes=torch.zeros(S, B, 2, 6, dtype=torch.float32),
        count=torch.arange(S * B, dtype=torch.int64).view(S, B),
        items=torch.zeros(S, B, 2, 3, dtype=torch.float32),
        reward=torch.tensor(reward, dtype=torch.float32),
        done=torch.tensor(done, dtype=torch.bool),
    )


def test_value_dataset_drops_one_row_per_cut_bin() -> None:
    S = 7
    rollout = collect_rollout(make_env(), first_valid_actions, S)
    cut_bins = int((~rollout.done[-1]).sum())
    assert cut_bins > 0

    data = value_dataset(rollout, torch.zeros(BINS))

    N = S * BINS - cut_bins
    assert data.boxes.shape == (N, MAX_ITEMS, 6)
    assert data.count.shape == (N,)
    assert data.items.shape == (N, LOOKAHEAD, 3)
    assert data.target.shape == (N,)
    assert not data.target.isnan().any()


def test_value_dataset_rejects_nan_last_value_for_a_cut_bin() -> None:
    cut = hand_rollout([[0.1, 0.3], [0.2, 0.3]], [[False, False], [False, True]])
    with pytest.raises(ValueError, match="NaN"):
        value_dataset(cut, torch.tensor([NAN, NAN]))
    # Bin 1 is not cut, so only bin 0's last_value matters.
    data = value_dataset(cut, torch.tensor([0.5, NAN]))
    assert data.target.shape == (3,)


def test_value_dataset_keeps_the_last_row_of_a_finished_bin() -> None:
    # Bin 0 is cut and loses its last row; bin 1 ends on its last step.
    rollout = hand_rollout(
        [[0.1, 0.3], [0.2, 0.3], [0.4, 0.3]],
        [[False, False], [False, False], [False, True]],
    )
    data = value_dataset(rollout, torch.tensor([0.5, 0.0]))
    assert data.target.shape == (5,)

    # Rows are identified by the id in count: s * B + b.
    ids = data.count.tolist()
    assert sorted(ids) == [0, 1, 2, 3, 5]  # row (2, 0), id 4, is dropped
    target_of = dict(zip(ids, data.target.tolist(), strict=True))
    expected = {0: 1.1, 1: 0.6, 2: 0.9, 3: 0.3, 5: 0.0}
    for row_id, value in expected.items():
        assert target_of[row_id] == pytest.approx(value)


def test_value_dataset_rows_keep_their_afterstate_together() -> None:
    S = 12
    rollout = collect_rollout(make_env(), first_valid_actions, S)
    data = value_dataset(rollout, torch.zeros(BINS))
    # In every sample, exactly the first count rows of boxes are filled.
    filled = (data.boxes != 0).any(dim=2)  # (N, max_items)
    row = torch.arange(MAX_ITEMS)
    assert torch.equal(filled, row[None, :] < data.count[:, None])
    # The last item slot of every sample is the unknown item.
    assert (data.items[:, -1] == 0).all()
