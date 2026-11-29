"""Tests for the uniformly random policy in 3D."""

import dataclasses
import functools

import pytest
import torch

from binpack3d.env.environment import BinPackingEnv
from binpack3d.env.generators import UniformGenerator
from binpack3d.policies.random import random_actions
from binpack3d.policy_iteration.collection import collect_rollout

BINS = 4
MAX_ITEMS = 8


def make_env(device: str = "cpu") -> BinPackingEnv:
    return BinPackingEnv(
        batch_size=BINS,
        bin_size=(1.2, 0.8, 1.0),
        max_items=MAX_ITEMS,
        lookahead=3,
        selection_window=2,
        generator=UniformGenerator(min_size=0.1, max_size=0.4),
        seed=0,
        device=device,
    )


def seeded(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def test_the_action_is_valid_and_the_environment_takes_it(device: str) -> None:
    env = make_env(device)
    obs = env.reset()
    actions = random_actions(obs, seeded(0))

    assert actions.shape == (BINS,)
    assert actions.dtype == torch.int64
    assert actions.device.type == device
    assert obs.valid[torch.arange(BINS, device=actions.device), actions].all()
    env.step(actions)


def test_the_same_seed_gives_the_same_actions_on_every_device(device: str) -> None:
    on_cpu = random_actions(make_env("cpu").reset(), seeded(0))
    on_device = random_actions(make_env(device).reset(), seeded(0))
    assert torch.equal(on_device.cpu(), on_cpu)
    assert not torch.equal(random_actions(make_env().reset(), seeded(1)), on_cpu)


def test_every_valid_candidate_is_equally_likely() -> None:
    # 3000 copies of one bin whose mask allows exactly three candidates.
    obs = make_env().reset()
    copies = obs.subset(torch.zeros(3000, dtype=torch.int64))
    valid = torch.zeros_like(copies.valid)
    allowed = [0, 37, 140]
    valid[:, allowed] = True
    actions = random_actions(dataclasses.replace(copies, valid=valid), seeded(0))

    drawn = actions.tolist()
    assert set(drawn) == set(allowed)
    for candidate in allowed:
        # Expected 1000 each; the standard deviation is about 26.
        assert abs(drawn.count(candidate) - 1000) < 130


def test_a_bin_without_a_valid_candidate_raises() -> None:
    obs = make_env().reset()
    valid = obs.valid.clone()
    valid[2] = False
    with pytest.raises(ValueError, match=r"bins \[2\]"):
        random_actions(dataclasses.replace(obs, valid=valid), seeded(0))


def test_bound_to_a_generator_it_is_a_policy(device: str) -> None:
    env = make_env(device)
    policy = functools.partial(random_actions, generator=seeded(0))
    # A bin is done after MAX_ITEMS placements at the latest.
    rollout = collect_rollout(env, policy, 12)
    assert rollout.reward.shape == (12, BINS)
    assert rollout.done.any(dim=0).all()
