"""Tests for scoring candidates and choosing the greedy action."""

import dataclasses

import pytest
import torch
from helpers3d import random_valid_actions

from binpack3d.env.afterstates import candidate_afterstates
from binpack3d.env.environment import BinPackingEnv, Observation
from binpack3d.env.generators import UniformGenerator
from binpack3d.policy_iteration.acting import greedy_actions, one_step_scores
from binpack3d.policy_iteration.collection import collect_rollout
from binpack3d.policy_iteration.value import ValueNetwork

BINS = 4
MAX_ITEMS = 8
LOOKAHEAD = 3
WINDOW = 2
CHUNK = 64


def make_env(device: str = "cpu") -> BinPackingEnv:
    """A small seeded environment; every test builds its own copy."""
    return BinPackingEnv(
        batch_size=BINS,
        bin_size=(1.2, 0.8, 1.0),
        max_items=MAX_ITEMS,
        lookahead=LOOKAHEAD,
        selection_window=WINDOW,
        generator=UniformGenerator(min_size=0.1, max_size=0.4),
        seed=0,
        device=device,
    )


def played(device: str = "cpu") -> tuple[BinPackingEnv, Observation]:
    """The environment after three random placements in every bin."""
    env = make_env(device)
    rng = torch.Generator().manual_seed(0)
    obs = env.reset()
    for _ in range(3):
        obs, _, _ = env.step(random_valid_actions(obs.valid, rng))
    assert not env.done.any()
    return env, obs


def network(device: str = "cpu") -> ValueNetwork:
    """A small network with seeded weights."""
    torch.manual_seed(0)
    return ValueNetwork(LOOKAHEAD, WINDOW, width=16, feedforward_width=32).to(device)


def scores_of(model: ValueNetwork, env: BinPackingEnv, obs: Observation, chunk: int):
    return one_step_scores(model, obs, env.selection_window, env.bin_size, chunk)


# --- one_step_scores -----------------------------------------------------------


def test_scores_have_one_entry_per_candidate(device: str) -> None:
    env, obs = played(device)
    scores = scores_of(network(device), env, obs, CHUNK)
    assert scores.shape == (BINS, env.num_candidates)
    assert scores.dtype == torch.float32
    assert scores.device.type == device
    assert not scores.requires_grad


def test_a_valid_candidate_scores_reward_plus_value(device: str) -> None:
    env, obs = played(device)
    model = network(device)
    scores = scores_of(model, env, obs, CHUNK)

    # By hand: every valid pair at once, in the row-major order of obs.valid.
    pairs = obs.valid.nonzero()
    boxes_after, count_after, items_after, reward = candidate_afterstates(
        obs, pairs[:, 0], pairs[:, 1], env.selection_window, env.bin_size
    )
    with torch.no_grad():
        value = model(boxes_after, count_after, items_after, env.bin_size)

    assert torch.allclose(scores[obs.valid], reward + value, atol=1e-5)


def test_an_invalid_candidate_scores_minus_infinity(device: str) -> None:
    env, obs = played(device)
    scores = scores_of(network(device), env, obs, CHUNK)
    assert (scores[~obs.valid] == -torch.inf).all()
    assert scores[obs.valid].isfinite().all()


@pytest.mark.parametrize("chunk", [1, 7, 10_000])
def test_the_chunk_size_does_not_change_the_scores(device: str, chunk: int) -> None:
    env, obs = played(device)
    model = network(device)
    expected = scores_of(model, env, obs, CHUNK)
    scores = scores_of(model, env, obs, chunk)
    assert torch.equal(scores.isfinite(), expected.isfinite())
    assert torch.allclose(scores[obs.valid], expected[obs.valid], atol=1e-5)


def test_a_bin_without_valid_candidates_scores_minus_infinity(device: str) -> None:
    env, obs = played(device)
    model = network(device)
    expected = scores_of(model, env, obs, CHUNK)
    valid = obs.valid.clone()
    valid[1] = False
    scores = scores_of(model, env, dataclasses.replace(obs, valid=valid), CHUNK)

    assert (scores[1] == -torch.inf).all()
    # The other bins are scored as before.
    others = [0, 2, 3]
    assert torch.allclose(scores[others], expected[others], atol=1e-5)


def test_no_valid_candidates_at_all_scores_minus_infinity(device: str) -> None:
    env, obs = played(device)
    no_valid = dataclasses.replace(obs, valid=torch.zeros_like(obs.valid))
    scores = scores_of(network(device), env, no_valid, CHUNK)
    assert scores.shape == (BINS, env.num_candidates)
    assert (scores == -torch.inf).all()


def test_a_chunk_size_below_one_raises() -> None:
    env, obs = played()
    with pytest.raises(ValueError, match="chunk_size"):
        scores_of(network(), env, obs, 0)


# --- greedy_actions ------------------------------------------------------------


def test_greedy_takes_the_best_score_and_the_lowest_index_on_ties() -> None:
    inf = torch.inf
    scores = torch.tensor([[-inf, 1.0, 1.0, 0.5], [2.0, -inf, 0.0, -inf]])
    assert greedy_actions(scores).tolist() == [1, 0]


def test_greedy_raises_on_a_bin_without_a_finite_score() -> None:
    inf = torch.inf
    scores = torch.tensor([[0.0, 1.0], [-inf, -inf], [3.0, -inf]])
    with pytest.raises(ValueError, match=r"bins \[1\]"):
        greedy_actions(scores)


def test_the_greedy_action_is_valid_and_the_environment_takes_it(device: str) -> None:
    env, obs = played(device)
    scores = scores_of(network(device), env, obs, CHUNK)
    actions = greedy_actions(scores)

    rows = torch.arange(BINS, device=actions.device)
    assert obs.valid[rows, actions].all()
    assert torch.equal(scores[rows, actions], scores.max(dim=1).values)
    env.step(actions)


def test_the_greedy_policy_plays_a_rollout(device: str) -> None:
    env = make_env(device)
    model = network(device)

    def policy(obs: Observation) -> torch.Tensor:
        return greedy_actions(scores_of(model, env, obs, CHUNK))

    # A bin is done after MAX_ITEMS placements at the latest, so 12 steps
    # cross an episode boundary in every bin.
    rollout = collect_rollout(env, policy, 12)
    assert rollout.reward.shape == (12, BINS)
    assert rollout.done.any(dim=0).all()
