"""Core invariant and smoke tests for binpack3d."""

import functools
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from binpack3d.env.afterstates import candidate_afterstates
from binpack3d.env.environment import BinPackingEnv
from binpack3d.env.generators import UniformGenerator
from binpack3d.evaluation import EvaluationSet, evaluate
from binpack3d.policies.random import random_actions
from binpack3d.policy_iteration.acting import one_step_scores
from binpack3d.policy_iteration.collection import (
    Rollout,
    bootstrapped_targets,
    collect_rollout,
    value_dataset,
)
from binpack3d.policy_iteration.training import train
from binpack3d.policy_iteration.value import ValueNetwork

BIN_SIZE = (1.2, 0.8, 1.0)


def test_3d_geometry_invariants(device: str) -> None:
    env = BinPackingEnv(
        batch_size=4,
        bin_size=BIN_SIZE,
        max_items=16,
        lookahead=3,
        selection_window=2,
        generator=UniformGenerator(min_size=0.2, max_size=0.4),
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

    assert torch.allclose(env.fill_ratio, total_reward, atol=1e-5)

    margin = env.tolerance / 2
    bin_size = env.bin_size.cpu()
    for b in range(4):
        n = int(obs.count[b])
        boxes = obs.boxes[b, :n].cpu()
        lo, hi = boxes[:, :3], boxes[:, 3:]

        # Every box stays inside [0, bin_size].
        assert (lo >= -margin).all() and (hi <= bin_size + margin).all()

        # No two boxes overlap in 3D interior.
        separated = (lo[None, :, :] >= hi[:, None, :] - margin) | (
            lo[:, None, :] >= hi[None, :, :] - margin
        )
        eye = torch.eye(n, dtype=torch.bool)
        assert (separated.any(dim=-1) | eye).all()

        # Every box rests on the floor or directly on top of a box under its XY footprint.
        xy_overlap = (lo[:, None, :2] < hi[None, :, :2] - margin) & (
            hi[:, None, :2] > lo[None, :, :2] + margin
        )
        under = xy_overlap.all(dim=-1) & (~eye)
        on_box = (under & ((lo[:, None, 2] - hi[None, :, 2]).abs() <= margin)).any(
            dim=1
        )
        assert ((lo[:, 2] <= margin) | on_box).all()


def test_afterstates_match_env_step() -> None:
    env = BinPackingEnv(
        batch_size=4,
        bin_size=BIN_SIZE,
        max_items=8,
        lookahead=3,
        selection_window=2,
        generator=UniformGenerator(min_size=0.2, max_size=0.4),
        seed=0,
    )
    obs = env.reset()
    actions = random_actions(obs, torch.Generator().manual_seed(0))
    boxes_after, count_after, items_after, reward_after = candidate_afterstates(
        obs, torch.arange(4), actions, env.selection_window, env.bin_size
    )
    next_obs, reward, done = env.step(actions)

    assert torch.equal(boxes_after, next_obs.boxes)
    assert torch.equal(count_after, next_obs.count)
    assert torch.equal(items_after[~done, :-1], next_obs.items[~done, :-1])
    assert torch.allclose(reward_after, reward, atol=1e-6)


def test_value_network_symmetries() -> None:
    env = BinPackingEnv(
        batch_size=4,
        bin_size=BIN_SIZE,
        max_items=8,
        lookahead=3,
        selection_window=1,
        generator=UniformGenerator(min_size=0.1, max_size=0.4),
        seed=0,
    )
    policy = functools.partial(
        random_actions, generator=torch.Generator().manual_seed(0)
    )
    rollout = collect_rollout(env, policy, 12)
    data = value_dataset(rollout, torch.zeros(4))

    torch.manual_seed(0)
    net_m1 = ValueNetwork(3, 1, width=16, feedforward_width=32)
    values = net_m1(data.boxes, data.count, data.items, env.bin_size)

    # Invariant to placed-box order.
    perm_rng = torch.Generator().manual_seed(1)
    permuted = data.boxes.clone()
    for i in range(len(permuted)):
        c = int(data.count[i])
        permuted[i, :c] = data.boxes[i, torch.randperm(c, generator=perm_rng)]
    assert torch.allclose(
        net_m1(permuted, data.count, data.items, env.bin_size), values, atol=1e-5
    )

    # Sensitive to item order when waiting times differ (m=1), invariant when equal (m=3).
    swapped = data.items.clone()
    swapped[:, [0, 1]] = data.items[:, [1, 0]]
    assert not torch.allclose(
        net_m1(data.boxes, data.count, swapped, env.bin_size), values, atol=1e-4
    )
    torch.manual_seed(0)
    net_m3 = ValueNetwork(3, 3, width=16, feedforward_width=32)
    assert torch.allclose(
        net_m3(data.boxes, data.count, data.items, env.bin_size),
        net_m3(data.boxes, data.count, swapped, env.bin_size),
        atol=1e-5,
    )

    # Identical in train and eval modes (no dropout).
    net_m1.eval()
    assert torch.allclose(
        net_m1(data.boxes, data.count, data.items, env.bin_size), values, atol=1e-5
    )


def test_bootstrapped_targets() -> None:
    reward = torch.tensor([[0.1, 0.2], [0.3, 0.1], [0.2, 0.4]])
    done = torch.tensor([[False, False], [True, False], [False, False]])
    last_value = torch.tensor([0.5, 0.6])

    targets = bootstrapped_targets(reward, done, last_value)
    expected = torch.tensor([[0.3, 1.1], [0.0, 1.0], [0.5, 0.6]])
    assert torch.allclose(targets, expected, atol=1e-6)

    rollout = Rollout(
        boxes=torch.zeros((3, 2, 4, 6)),
        count=torch.ones((3, 2), dtype=torch.int64),
        items=torch.zeros((3, 2, 2, 3)),
        reward=reward,
        done=done,
    )
    assert value_dataset(rollout, last_value).target.shape == (4,)


def test_one_step_scores_chunk_invariant(device: str) -> None:
    env = BinPackingEnv(
        batch_size=4,
        bin_size=BIN_SIZE,
        max_items=8,
        lookahead=3,
        selection_window=2,
        generator=UniformGenerator(min_size=0.1, max_size=0.4),
        seed=0,
        device=device,
    )
    rng = torch.Generator().manual_seed(0)
    obs = env.reset()
    for _ in range(3):
        obs, _, _ = env.step(random_actions(obs, rng))

    torch.manual_seed(0)
    model = ValueNetwork(3, 2, width=16, feedforward_width=32).to(device)
    chunked = one_step_scores(model, obs, env.selection_window, env.bin_size, 7)
    full = one_step_scores(model, obs, env.selection_window, env.bin_size, 10_000)

    assert (chunked[~obs.valid] == -torch.inf).all()
    assert torch.allclose(chunked[obs.valid], full[obs.valid], atol=1e-5)


def test_train_and_checkpoint_smoke(device: str, tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    gen = UniformGenerator(min_size=0.2, max_size=0.5)
    env = BinPackingEnv(
        batch_size=4,
        bin_size=BIN_SIZE,
        max_items=8,
        lookahead=3,
        selection_window=1,
        generator=gen,
        seed=0,
        device=device,
    )
    eval_set = EvaluationSet(
        bin_size=BIN_SIZE,
        max_items=8,
        generator=gen,
        seed=100,
        num_bins=3,
        episodes_per_bin=2,
    )
    torch.manual_seed(0)
    model = ValueNetwork(3, 1, width=16, feedforward_width=32).to(device)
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
    assert {p.name for p in ckpt_dir.iterdir()} == {
        "network_round_1.pt",
        "network_round_2.pt",
        "network.pt",
    }
    ValueNetwork(3, 1, width=16, feedforward_width=32).load_state_dict(
        torch.load(ckpt_dir / "network.pt")
    )

    policy = functools.partial(
        random_actions, generator=torch.Generator().manual_seed(0)
    )
    result = evaluate(eval_set, policy, lookahead=3, device=device)
    assert ((result.fill > 0) & (result.fill <= 1)).all()
    assert result.full_list.dtype == torch.bool
