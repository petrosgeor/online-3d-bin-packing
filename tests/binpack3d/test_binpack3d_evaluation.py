"""Tests for evaluating a policy on a fixed set of 3D item sequences."""

import functools

import torch
from helpers3d import FixedGenerator, first_valid_actions

from binpack3d.env.environment import BinPackingEnv, Observation
from binpack3d.env.generators import UniformGenerator
from binpack3d.evaluation import EvaluationSet, evaluate, evaluation_env
from binpack3d.policies.random import random_actions

BIN_SIZE = (1.2, 0.8, 1.0)


def small_set() -> EvaluationSet:
    return EvaluationSet(
        bin_size=BIN_SIZE,
        max_items=16,
        generator=UniformGenerator(min_size=0.2, max_size=0.5),
        num_bins=5,
        episodes_per_bin=3,
    )


def test_evaluate_returns_one_outcome_per_episode(device: str) -> None:
    eval_set = small_set()
    result = evaluate(eval_set, first_valid_actions, lookahead=3, device=device)
    assert result.fill.shape == result.full_list.shape == (eval_set.num_episodes,)
    assert result.fill.device.type == result.full_list.device.type == "cpu"
    assert result.full_list.dtype == torch.bool
    assert ((result.fill > 0) & (result.fill <= 1)).all()


def test_evaluate_is_deterministic_for_a_deterministic_policy() -> None:
    eval_set = small_set()
    first = evaluate(eval_set, first_valid_actions, lookahead=3, selection_window=2)
    second = evaluate(eval_set, first_valid_actions, lookahead=3, selection_window=2)
    assert torch.equal(first.fill, second.fill)
    assert torch.equal(first.full_list, second.full_list)


def test_evaluate_matches_playing_each_sequence_alone() -> None:
    """Entry j * num_bins + b is bin b's episode j, played to its end."""
    eval_set = small_set()
    result = evaluate(eval_set, first_valid_actions, lookahead=2)
    for j in range(eval_set.episodes_per_bin):
        for b in range(eval_set.num_bins):
            env = evaluation_env(eval_set, lookahead=2)
            only_b = torch.zeros(eval_set.num_bins, dtype=torch.bool)
            only_b[b] = True
            obs = env.reset(only_b)  # bin b's episode 0
            for _ in range(j):  # advance bin b to its episode j
                obs = env.reset(only_b)
            bins_indices = torch.tensor([b])
            while not env.done[b]:
                actions = first_valid_actions(obs.subset(bins_indices))
                obs, _, _ = env.step(actions, bins_indices)
            assert result.fill[j * eval_set.num_bins + b] == env.fill_ratio[b]


def test_evaluation_env_is_new_and_uses_the_set() -> None:
    eval_set = small_set()
    env = evaluation_env(eval_set, lookahead=3, selection_window=2)
    assert isinstance(env, BinPackingEnv)
    assert (env.batch_size, env.seed, env.max_items) == (5, eval_set.seed, 16)
    assert (env.lookahead, env.selection_window) == (3, 2)
    assert env is not evaluation_env(eval_set, lookahead=3)


def test_evaluate_shows_the_policy_only_playing_bins() -> None:
    seen: list[int] = []
    draw = functools.partial(random_actions, generator=torch.Generator().manual_seed(0))

    def policy(obs: Observation) -> torch.Tensor:
        assert obs.valid.any(dim=1).all()  # no done bin
        seen.append(obs.boxes.shape[0])
        return draw(obs)

    evaluate(small_set(), policy, lookahead=3)
    assert max(seen) == 5 and min(seen) < 5


def test_an_episode_that_fills_the_box_list_is_marked() -> None:
    # Small cubes: four of them always fit, so every episode ends with a full
    # list of four boxes.
    eval_set = EvaluationSet(
        bin_size=(1.0, 1.0, 1.0),
        max_items=4,
        generator=FixedGenerator([(0.1, 0.1, 0.1)]),
        num_bins=3,
        episodes_per_bin=2,
    )
    result = evaluate(eval_set, first_valid_actions, lookahead=2)
    assert result.full_list.all()
    assert torch.allclose(result.fill, torch.full((6,), 4 * 0.001), atol=1e-6)


def test_an_episode_that_runs_out_of_space_is_not_marked() -> None:
    # Large items fill the bin long before 64 boxes.
    eval_set = EvaluationSet(
        bin_size=BIN_SIZE,
        max_items=64,
        generator=UniformGenerator(min_size=0.3, max_size=0.5),
        num_bins=3,
        episodes_per_bin=2,
    )
    result = evaluate(eval_set, first_valid_actions, lookahead=2)
    assert not result.full_list.any()
