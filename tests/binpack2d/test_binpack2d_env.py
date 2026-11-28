from typing import Any

import pytest
import torch
from helpers2d import FixedGenerator, random_valid_actions

from binpack2d.env.environment import BinPackingEnv
from binpack2d.env.generators import CuttingGenerator, UniformGenerator


def make_env(**overrides: Any) -> BinPackingEnv:
    args: dict[str, Any] = {
        "batch_size": 4,
        "height": 10,
        "width": 10,
        "lookahead": 3,
        "selection_window": 2,
        "seed": 0,
    }
    return BinPackingEnv(**(args | overrides))


# --- reset -------------------------------------------------------------------


def test_reset_gives_empty_grids_and_first_k_items(device):
    env = make_env(device=device)
    obs = env.reset()
    assert obs.grid.shape == (4, 10, 10) and not obs.grid.any()
    assert torch.equal(obs.items, env.sequences[:, :3])
    assert obs.mask.shape == (4, 2, 10, 10)
    assert not env.done.any()
    assert torch.equal(env.fill_ratio, torch.zeros(4, device=device))
    assert torch.equal(env.episode_index.cpu(), torch.zeros(4, dtype=torch.int64))


def test_window_is_padded_when_sequence_is_shorter_than_lookahead():
    env = make_env(lookahead=4, generator=CuttingGenerator(num_items=2))
    obs = env.reset()
    assert (obs.items[:, :2] > 0).all() and (obs.items[:, 2:] == 0).all()


# --- seeding guarantee: bin b's j-th sequence depends only on (seed, b, j) ---


def test_sequences_do_not_depend_on_reset_schedule():
    a, b = make_env(), make_env()
    a.reset()
    b.reset()
    first = b.sequences.clone()  # every bin at episode 0
    a.reset(torch.tensor([True, False, False, False]))  # only bin 0 moves to episode 1
    b.reset()  # every bin moves to episode 1
    assert torch.equal(a.sequences[0], b.sequences[0])  # (seed, 0, 1) in both
    assert torch.equal(a.sequences[1], first[1])  # (seed, 1, 0) in both


def test_shared_items_gives_every_bin_the_same_jth_sequence():
    env = make_env(shared_items=True)
    env.reset()
    assert (env.sequences == env.sequences[0]).all()
    env.reset(torch.tensor([True, False, False, False]))
    assert not torch.equal(env.sequences[0], env.sequences[1])
    env.reset(torch.tensor([False, True, False, False]))
    assert torch.equal(env.sequences[0], env.sequences[1])


# --- step ---------------------------------------------------------------------


def act(i: int, r: int, c: int) -> torch.Tensor:
    """A one-bin action: place visible item i with its top-left corner at (r, c)."""
    return torch.tensor([[i, r, c]])


def test_place_item_sets_cells_reward_and_window():
    env = BinPackingEnv(
        1, 3, 4, lookahead=2, generator=FixedGenerator([(2, 3), (1, 1)])
    )
    env.reset()
    obs, reward, done = env.step(act(0, 1, 0))  # rows 1-2, cols 0-2
    expected = torch.zeros(3, 4, dtype=torch.uint8)
    expected[1:3, 0:3] = 1
    assert torch.equal(obs.grid[0], expected)
    assert torch.allclose(reward, torch.tensor([0.5]))  # 6 / 12
    assert obs.items[0].tolist() == [[1, 1], [0, 0]]
    assert not done[0]


def test_choosing_a_middle_item_shifts_the_rest_forward():
    env = BinPackingEnv(
        1,
        5,
        5,
        lookahead=3,
        selection_window=3,
        generator=FixedGenerator([(1, 1), (1, 2), (1, 3), (2, 1)]),
    )
    env.reset()
    obs, _, _ = env.step(act(1, 0, 0))
    assert obs.items[0].tolist() == [[1, 1], [1, 3], [2, 1]]


@pytest.mark.parametrize(("m", "expect_done"), [(1, True), (2, False)])
def test_bin_ends_only_when_no_selectable_item_fits(m, expect_done):
    env = BinPackingEnv(
        1,
        2,
        2,
        lookahead=2,
        selection_window=m,
        generator=FixedGenerator([(1, 1), (2, 2), (1, 1)]),
    )
    env.reset()
    _, _, done = env.step(act(0, 0, 0))  # front item is now (2, 2)
    assert done[0].item() is expect_done


def test_bin_is_done_when_sequence_is_exhausted():
    env = BinPackingEnv(
        1, 3, 3, lookahead=3, generator=FixedGenerator([(1, 1), (1, 1)])
    )
    env.reset()
    env.step(act(0, 0, 0))
    _, _, done = env.step(act(0, 2, 2))
    assert done[0] and torch.allclose(env.fill_ratio, torch.tensor([2 / 9]))


def test_step_raises_when_any_bin_is_done_and_changes_nothing():
    # One whole-bin item: placing it ends the episode.
    env = BinPackingEnv(2, 3, 5, lookahead=1, generator=FixedGenerator([(3, 5)]))
    env.reset()
    _, _, done = env.step(torch.zeros(2, 3, dtype=torch.int64))
    assert done.all()
    before = env.reset(torch.tensor([False, True]))  # bin 0 stays done, bin 1 restarts
    # Bin 1's action is valid, but bin 0 is done, so the whole step is refused.
    with pytest.raises(RuntimeError, match=r"bins \[0\] are done"):
        env.step(torch.zeros(2, 3, dtype=torch.int64))
    after = env.observation
    assert torch.equal(after.grid, before.grid) and torch.equal(
        after.items, before.items
    )
    # After resetting the done bin, the same step goes through.
    env.reset(env.done)
    _, reward, _ = env.step(torch.zeros(2, 3, dtype=torch.int64))
    assert reward.tolist() == [1.0, 1.0]


@pytest.mark.parametrize("bad", [(0, 0, 0), (0, 0, 2), (1, 2, 2), (0, -1, 2)])
def test_invalid_action_raises_and_changes_nothing(bad):
    # Both bins first place (2, 2) at (0, 0); the front item is then (1, 2) on a
    # 3x3 bin. Bin 0 then gets a valid action, bin 1 a bad one.
    # bad: overlap / rectangle out of bounds (cols 2-3) / item index >= m / negative row
    env = BinPackingEnv(
        2, 3, 3, lookahead=2, generator=FixedGenerator([(2, 2), (1, 2), (1, 1)])
    )
    env.reset()
    env.step(torch.tensor([[0, 0, 0], [0, 0, 0]]))
    before = env.observation
    with pytest.raises(ValueError, match=r"for bins \[1\]"):
        env.step(torch.tensor([[0, 2, 0], list(bad)]))
    after = env.observation
    assert torch.equal(after.grid, before.grid) and torch.equal(
        after.items, before.items
    )


# --- stepping a subset of the bins ------------------------------------------


def test_step_subset_changes_only_listed_bins(device):
    env = make_env(device=device)
    before = env.reset()
    rng = torch.Generator().manual_seed(0)
    bins_indices = torch.tensor([2, 0], device=device)
    actions = random_valid_actions(before.mask, rng)[bins_indices]
    obs, reward, done = env.step(actions, bins_indices)
    assert reward.shape == (4,) and done.shape == (4,)
    assert reward[1] == 0 and reward[3] == 0  # not listed: nothing placed
    for b in (1, 3):  # not listed: untouched
        assert torch.equal(obs.grid[b], before.grid[b])
        assert torch.equal(obs.items[b], before.items[b])
    # every bin's reward is the area it gained, positive only where listed
    fill = obs.grid.float().mean(dim=(1, 2))
    assert torch.allclose(fill, reward)
    assert (reward[bins_indices] > 0).all()


def test_step_subset_matches_full_step_bin_by_bin():
    full, part = make_env(), make_env()
    obs = full.reset()
    part.reset()
    actions = random_valid_actions(obs.mask, torch.Generator().manual_seed(1))
    full_obs, full_reward, full_done = full.step(actions)
    order = torch.tensor([3, 1, 0, 2])
    _, first_reward, _ = part.step(actions[order[:2]], order[:2])
    part_obs, second_reward, part_done = part.step(actions[order[2:]], order[2:])
    assert torch.equal(part_obs.grid, full_obs.grid)
    assert torch.equal(part_obs.items, full_obs.items)
    assert torch.equal(part_obs.mask, full_obs.mask)
    assert torch.equal(part_done, full_done)
    assert torch.equal(first_reward + second_reward, full_reward)


def test_reset_mask_restarts_a_mid_episode_bin_only():
    env = make_env()
    obs = env.reset()
    obs, _, _ = env.step(
        random_valid_actions(obs.mask, torch.Generator().manual_seed(0))
    )
    obs2 = env.reset(torch.tensor([True, False, False, False]))
    assert not obs2.grid[0].any() and torch.equal(obs2.grid[1:], obs.grid[1:])


@pytest.mark.parametrize(
    "generator", [UniformGenerator(), CuttingGenerator(num_items=10)]
)
def test_random_rollout_invariants(device, generator):
    env = BinPackingEnv(
        8, 6, 9, lookahead=3, selection_window=2, generator=generator, device=device
    )
    obs, rng = env.reset(), torch.Generator().manual_seed(1)
    batch = torch.arange(8, device=device)
    # Both are per bin, counted over the bin's current episode only.
    total = torch.zeros(8, device=device)  # summed rewards
    placed_area = torch.zeros(8, device=device)  # summed item areas, in cells
    finished = torch.zeros(8, dtype=torch.bool, device=device)  # ended >= 1 episode
    # No episode can outlast 6 * 9 steps, so every bin finishes at least once.
    for _ in range(6 * 9 + 1):
        if finished.all():
            break
        # CPU actions on purpose: the environment must move them to its device.
        actions = random_valid_actions(obs.mask, rng).cpu()
        chosen = obs.items[batch, actions[:, 0].to(device)]
        obs, reward, done = env.step(actions)
        total += reward
        placed_area += (chosen[:, 0] * chosen[:, 1]).float()
        # Bins that just finished: check them while their final state is
        # still readable, then start their next episode.
        # 1. Summed rewards equal the fill ratio, and the grid's cell count
        #    equals the area placed (it would be smaller if cells overlapped).
        assert torch.allclose(total[done], env.fill_ratio[done], atol=1e-5)
        cells = obs.grid.sum((1, 2)).float()
        assert torch.equal(cells[done], placed_area[done])
        # 2. Record them, and restart their per-episode counts from 0.
        finished |= done
        total[done] = 0
        placed_area[done] = 0
        # 3. Reset them; the new observation carries their fresh masks.
        obs = env.reset(done)
    assert finished.all()
