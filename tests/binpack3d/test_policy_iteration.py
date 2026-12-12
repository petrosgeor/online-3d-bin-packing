"""Afterstate returns and greedy improvement."""

import torch

from binpack3d.env.environment import BinPackingEnv
from binpack3d.env.generators import UniformGenerator
from binpack3d.policies.placer import PlacerNetwork, placer_actions
from binpack3d.policy_iteration.acting import one_step_scores, sequential_actions
from binpack3d.policy_iteration.collection import (
    Rollout,
    bootstrapped_targets,
    value_dataset,
)
from binpack3d.policy_iteration.value import ValueNetwork


def test_returns_exclude_current_reward_and_stop_at_episode_boundaries() -> None:
    # Bin 0 restarts after step 2. Bin 1 continues past the rollout.
    reward = torch.tensor([[0.1, 0.2], [0.3, 0.1], [0.2, 0.4]])
    done = torch.tensor([[False, False], [True, False], [True, False]])
    last_value = torch.tensor([0.5, 0.6])
    expected = torch.tensor([[0.3, 1.1], [0.0, 1.0], [0.0, 0.6]])
    torch.testing.assert_close(bootstrapped_targets(reward, done, last_value), expected)

    # A cut episode's last afterstate would train against its own prediction.
    rollout = Rollout(
        boxes=torch.zeros((3, 2, 4, 6)),
        count=torch.tensor([[1, 1], [2, 2], [1, 3]]),
        items=torch.zeros((3, 2, 2, 3)),
        reward=reward,
        done=done,
    )
    data = value_dataset(rollout, last_value)
    torch.testing.assert_close(data.target, expected.flatten()[:-1])
    assert data.count.tolist() == [1, 1, 2, 2, 1]


def test_two_stage_policy_refines_only_the_chosen_item(device: str) -> None:
    env = BinPackingEnv(
        batch_size=3,
        bin_size=(1.2, 0.8, 1.0),
        max_items=8,
        lookahead=4,
        selection_window=3,
        generator=UniformGenerator(0.1, 0.3),
        device=device,
    )
    obs = env.reset()
    torch.manual_seed(2)
    value = ValueNetwork(4, 3, width=16, feedforward_width=32).to(device)
    placer = PlacerNetwork(4, width=16, feedforward_width=32).to(device)
    scores = one_step_scores(value, obs, 3, env.bin_size, chunk_size=64)

    # Stage 1 compares one proposal per item. Stage 2 can change its placement.
    proposals = torch.stack(
        [placer_actions(placer, obs, env.bin_size, slot, 3) for slot in range(3)], dim=1
    )
    chosen = scores.gather(1, proposals).argmax(dim=1)
    by_item = scores.reshape(3, 3, -1)
    bins = torch.arange(3, device=device)
    best = by_item[bins, chosen].argmax(dim=1)
    expected = chosen * by_item.size(-1) + best
    actual = sequential_actions(value, placer, obs, 3, env.bin_size, chunk_size=2)
    assert torch.equal(actual, expected)
    assert (scores[bins, actual] > scores[bins, proposals[bins, chosen]]).any()
