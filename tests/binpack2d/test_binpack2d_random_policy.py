"""Tests for the uniformly random policy in 2D."""

import dataclasses
import functools

import pytest
import torch

from binpack2d.env.environment import BinPackingEnv
from binpack2d.env.generators import UniformGenerator
from binpack2d.policies.random import random_actions
from binpack2d.policy_iteration.collection import collect_rollout

BINS = 4


def make_env(device: str = "cpu") -> BinPackingEnv:
    return BinPackingEnv(
        batch_size=BINS,
        height=10,
        width=10,
        lookahead=3,
        selection_window=2,
        generator=UniformGenerator(),
        seed=0,
        device=device,
    )


def seeded(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def test_the_action_is_valid_and_the_environment_takes_it(device: str) -> None:
    env = make_env(device)
    obs = env.reset()
    actions = random_actions(obs, seeded(0))

    assert actions.shape == (BINS, 3)
    assert actions.dtype == torch.int64
    assert actions.device.type == device
    item, row, col = actions.unbind(dim=1)
    assert obs.mask[torch.arange(BINS, device=actions.device), item, row, col].all()
    env.step(actions)


def test_the_same_seed_gives_the_same_actions_on_every_device(device: str) -> None:
    on_cpu = random_actions(make_env("cpu").reset(), seeded(0))
    on_device = random_actions(make_env(device).reset(), seeded(0))
    assert torch.equal(on_device.cpu(), on_cpu)
    assert not torch.equal(random_actions(make_env().reset(), seeded(1)), on_cpu)


def test_every_valid_placement_is_equally_likely() -> None:
    # 3000 copies of one bin whose mask allows exactly three placements.
    obs = make_env().reset()
    copies = obs.subset(torch.zeros(3000, dtype=torch.int64))
    mask = torch.zeros_like(copies.mask)
    allowed = [(0, 0, 0), (1, 4, 7), (1, 9, 9)]
    for item, row, col in allowed:
        mask[:, item, row, col] = True
    actions = random_actions(dataclasses.replace(copies, mask=mask), seeded(0))

    drawn = [tuple(a) for a in actions.tolist()]
    assert set(drawn) == set(allowed)
    for placement in allowed:
        # Expected 1000 each; the standard deviation is about 26.
        assert abs(drawn.count(placement) - 1000) < 130


def test_a_bin_without_a_valid_placement_raises() -> None:
    obs = make_env().reset()
    mask = obs.mask.clone()
    mask[2] = False
    with pytest.raises(ValueError, match=r"bins \[2\]"):
        random_actions(dataclasses.replace(obs, mask=mask), seeded(0))


def test_bound_to_a_generator_it_is_a_policy(device: str) -> None:
    env = make_env(device)
    policy = functools.partial(random_actions, generator=seeded(0))
    rollout = collect_rollout(env, policy, 30)
    assert rollout.reward.shape == (30, BINS)
    assert rollout.done.any(dim=0).all()
