"""Tests for scoring placements in chunks."""

import dataclasses

import pytest
import torch
from helpers2d import random_valid_actions

from binpack2d.env.environment import BinPackingEnv, Observation
from binpack2d.env.generators import UniformGenerator
from binpack2d.policy_iteration.acting import one_step_scores
from binpack2d.policy_iteration.value import ValueNetwork

LOOKAHEAD = 3
CHUNK = 64


def played(device: str = "cpu") -> Observation:
    """Four 10 x 10 bins after three random placements each."""
    env = BinPackingEnv(
        batch_size=4,
        height=10,
        width=10,
        lookahead=LOOKAHEAD,
        selection_window=2,
        generator=UniformGenerator(),
        seed=0,
        device=device,
    )
    rng = torch.Generator().manual_seed(0)
    obs = env.reset()
    for _ in range(3):
        obs, _, _ = env.step(random_valid_actions(obs.mask, rng))
    assert not env.done.any()
    return obs


def network(device: str = "cpu") -> ValueNetwork:
    """A network with seeded weights."""
    torch.manual_seed(0)
    return ValueNetwork(LOOKAHEAD).to(device)


@pytest.mark.parametrize("chunk", [1, 7, 10_000])
def test_the_chunk_size_does_not_change_the_scores(device: str, chunk: int) -> None:
    obs = played(device)
    model = network(device)
    expected = one_step_scores(model, obs, CHUNK)
    scores = one_step_scores(model, obs, chunk)
    assert torch.equal(scores.isfinite(), obs.mask)
    assert torch.equal(scores.isfinite(), expected.isfinite())
    assert torch.allclose(scores[obs.mask], expected[obs.mask], atol=1e-5)


def test_no_valid_placement_at_all_scores_minus_infinity(device: str) -> None:
    obs = played(device)
    no_valid = dataclasses.replace(obs, mask=torch.zeros_like(obs.mask))
    scores = one_step_scores(network(device), no_valid, CHUNK)
    assert scores.shape == obs.mask.shape
    assert scores.device.type == device
    assert (scores == -torch.inf).all()


def test_a_chunk_size_below_one_raises() -> None:
    with pytest.raises(ValueError, match="chunk_size"):
        one_step_scores(network(), played(), 0)
