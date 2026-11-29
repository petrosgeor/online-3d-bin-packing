"""Core invariant and smoke tests for binpack2d."""

from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from binpack2d.env.environment import BinPackingEnv
from binpack2d.env.generators import CuttingGenerator, UniformGenerator
from binpack2d.evaluation import EvaluationSet
from binpack2d.policies.random import random_actions
from binpack2d.policy_iteration.collection import (
    Rollout,
    bootstrapped_targets,
    chosen_afterstates,
    value_dataset,
)
from binpack2d.policy_iteration.training import train
from binpack2d.policy_iteration.value import ValueNetwork


def test_env_invariants_and_cutting_generator(device: str) -> None:
    env = BinPackingEnv(
        batch_size=4,
        height=8,
        width=8,
        lookahead=3,
        selection_window=2,
        generator=UniformGenerator(min_size=1, max_size=3),
        seed=0,
        device=device,
    )
    rng = torch.Generator().manual_seed(0)
    obs = env.reset()
    total_reward = torch.zeros(4, device=device)

    while not env.done.all():
        active = (~env.done).nonzero().flatten()
        actions = random_actions(obs.subset(active), rng)
        obs, reward, _ = env.step(actions, active)
        total_reward += reward
        assert ((obs.grid == 0) | (obs.grid == 1)).all()

    assert torch.allclose(env.fill_ratio, total_reward, atol=1e-5)

    pieces = CuttingGenerator(num_items=8, min_side=1).sample(
        8, 8, torch.Generator().manual_seed(0)
    )
    assert int((pieces[:, 0] * pieces[:, 1]).sum()) == 64


def test_afterstates_match_env_step() -> None:
    env = BinPackingEnv(
        batch_size=4,
        height=8,
        width=8,
        lookahead=3,
        selection_window=2,
        generator=UniformGenerator(min_size=1, max_size=3),
        seed=0,
    )
    obs = env.reset()
    actions = random_actions(obs, torch.Generator().manual_seed(0))
    grid_after, items_after = chosen_afterstates(obs, actions)
    next_obs, _, done = env.step(actions)

    assert torch.equal(grid_after, next_obs.grid)
    assert torch.equal(items_after[~done, :-1], next_obs.items[~done, :-1])


def test_bootstrapped_targets() -> None:
    reward = torch.tensor([[0.1, 0.2], [0.3, 0.1], [0.2, 0.4]])
    done = torch.tensor([[False, False], [True, False], [False, False]])
    last_value = torch.tensor([0.5, 0.6])

    targets = bootstrapped_targets(reward, done, last_value)
    expected = torch.tensor([[0.3, 1.1], [0.0, 1.0], [0.5, 0.6]])
    assert torch.allclose(targets, expected, atol=1e-6)

    rollout = Rollout(
        grid=torch.zeros((3, 2, 4, 4), dtype=torch.uint8),
        items=torch.zeros((3, 2, 2, 2), dtype=torch.int64),
        reward=reward,
        done=done,
    )
    dataset = value_dataset(rollout, last_value)
    # Both bins are cut at the last step, so 2 rows are dropped and 4 remain.
    assert dataset.target.shape == (4,)


def test_train_smoke(device: str, tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    gen = UniformGenerator(min_size=1, max_size=3)
    env = BinPackingEnv(
        batch_size=4,
        height=6,
        width=6,
        lookahead=3,
        generator=gen,
        seed=0,
        device=device,
    )
    eval_set = EvaluationSet(
        height=6, width=6, generator=gen, seed=100, num_bins=3, episodes_per_bin=2
    )
    torch.manual_seed(0)
    model = ValueNetwork(3).to(device)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}

    writer = SummaryWriter(str(tmp_path / "logs"))
    try:
        train(
            network=model,
            optimizer=torch.optim.Adam(model.parameters(), lr=1e-3),
            env=env,
            eval_set=eval_set,
            rounds=2,
            steps_per_bin=8,
            batch_size=16,
            eval_every=1,
            chunk_size=64,
            generator=torch.Generator().manual_seed(0),
            writer=writer,
            checkpoint_dir=ckpt_dir,
            save_every=1,
        )
    finally:
        writer.close()

    assert any(not torch.equal(p, before[n]) for n, p in model.named_parameters())
    ValueNetwork(3).load_state_dict(torch.load(ckpt_dir / "network.pt"))
