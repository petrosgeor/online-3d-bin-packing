"""Core invariant and smoke tests for binpack3d."""

import functools
from dataclasses import fields
from pathlib import Path

import pytest
import torch
from torch.utils.tensorboard import SummaryWriter

from binpack3d.env.afterstates import candidate_afterstates
from binpack3d.env.candidates import landed_candidates
from binpack3d.env.environment import BinPackingEnv, Observation
from binpack3d.env.generators import ConstantGenerator, UniformGenerator
from binpack3d.env.indexing import candidate_parts_from_index
from binpack3d.evaluation import EvaluationSet, evaluate
from binpack3d.policies.random import random_actions
from binpack3d.policy_iteration.acting import greedy_actions, one_step_scores
from binpack3d.policy_iteration.collection import (
    Rollout,
    bootstrapped_targets,
    collect_rollout,
    value_dataset,
)
from binpack3d.policy_iteration.distillation import (
    CollectionStats,
    PolicyDataset,
    collect_policy_dataset,
    epsilon_greedy_actions,
)
from binpack3d.policy_iteration.rollout import rollout_scores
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

    # Invariant to the number of padding rows after the placed boxes.
    padded = torch.cat([data.boxes, torch.zeros_like(data.boxes)], dim=1)
    assert torch.allclose(
        net_m1(padded, data.count, data.items, env.bin_size), values, atol=1e-5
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


def test_rollout_scores_depth_zero_matches_one_step(device: str) -> None:
    gen = UniformGenerator(min_size=0.1, max_size=0.4)
    env = BinPackingEnv(
        batch_size=3,
        bin_size=BIN_SIZE,
        max_items=8,
        lookahead=3,
        selection_window=1,
        generator=gen,
        seed=0,
        device=device,
    )
    rng = torch.Generator().manual_seed(0)
    obs = env.reset()
    for _ in range(2):
        obs, _, _ = env.step(random_actions(obs, rng))

    torch.manual_seed(0)
    model = ValueNetwork(3, 1, width=16, feedforward_width=32).to(device)

    def base_policy(sim_obs: Observation) -> torch.Tensor:
        return greedy_actions(
            one_step_scores(model, sim_obs, env.selection_window, env.bin_size, 64)
        )

    expected = one_step_scores(model, obs, env.selection_window, env.bin_size, 64)
    actual = rollout_scores(
        network=model,
        base_policy=base_policy,
        obs=obs,
        selection_window=env.selection_window,
        bin_size=env.bin_size,
        tolerance=env.tolerance,
        item_generator=gen,
        depth=0,
        num_samples=2,
        rng=torch.Generator().manual_seed(0),
        score_chunk=64,
    )
    assert (actual[~obs.valid] == -torch.inf).all()
    assert torch.allclose(actual[obs.valid], expected[obs.valid], atol=1e-5)


def test_rollout_scores_invariants(device: str) -> None:
    gen = UniformGenerator(min_size=0.15, max_size=0.35)
    env = BinPackingEnv(
        batch_size=3,
        bin_size=BIN_SIZE,
        max_items=8,
        lookahead=3,
        selection_window=1,
        generator=gen,
        seed=1,
        device=device,
    )
    rng = torch.Generator().manual_seed(1)
    obs = env.reset()
    for _ in range(2):
        obs, _, _ = env.step(random_actions(obs, rng))

    torch.manual_seed(0)
    model = ValueNetwork(3, 1, width=16, feedforward_width=32).to(device)

    def base_policy(sim_obs: Observation) -> torch.Tensor:
        return greedy_actions(
            one_step_scores(model, sim_obs, env.selection_window, env.bin_size, 64)
        )

    def run(rollout_chunk: int, top_k: int | None) -> torch.Tensor:
        return rollout_scores(
            network=model,
            base_policy=base_policy,
            obs=obs,
            selection_window=env.selection_window,
            bin_size=env.bin_size,
            tolerance=env.tolerance,
            item_generator=gen,
            depth=2,
            num_samples=2,
            rng=torch.Generator().manual_seed(7),
            score_chunk=64,
            rollout_chunk=rollout_chunk,
            top_k=top_k,
        )

    chunked = run(rollout_chunk=3, top_k=None)
    full = run(rollout_chunk=10_000, top_k=None)
    repeat = run(rollout_chunk=10_000, top_k=None)
    full_top_k = run(rollout_chunk=10_000, top_k=obs.valid.shape[1])
    pruned = run(rollout_chunk=10_000, top_k=2)

    # Chunk invariance and determinism.
    assert (chunked[~obs.valid] == -torch.inf).all()
    assert torch.allclose(chunked[obs.valid], full[obs.valid], atol=1e-5)
    assert torch.equal(full, repeat)

    # top_k >= C matches unpruned; small top_k keeps <= k valid entries with matching CRN scores.
    assert torch.allclose(full_top_k[obs.valid], full[obs.valid], atol=1e-5)
    kept = pruned.isfinite()
    assert (kept <= obs.valid).all()
    assert (kept.sum(dim=1) <= 2).all()
    assert (kept.sum(dim=1) >= 1).all()
    assert torch.allclose(pruned[kept], full[kept], atol=1e-5)


def test_rollout_scores_dead_trajectory_zero_terminal_value() -> None:
    # Two 0.35 cubes cannot both fit in a 0.5 cube along any axis, so every
    # trajectory dies at tau = 1 and must not add the leaf value bias (10.0).
    gen = UniformGenerator(min_size=0.35, max_size=0.35)
    env = BinPackingEnv(
        batch_size=2,
        bin_size=(0.5, 0.5, 0.5),
        max_items=4,
        lookahead=2,
        selection_window=1,
        generator=gen,
        seed=0,
    )
    obs = env.reset()

    model = ValueNetwork(2, 1, width=16, feedforward_width=32)
    with torch.no_grad():
        model.value_head.weight.zero_()
        model.value_head.bias.fill_(10.0)

    def base_policy(sim_obs: Observation) -> torch.Tensor:
        return greedy_actions(
            one_step_scores(model, sim_obs, env.selection_window, env.bin_size, 64)
        )

    d0 = rollout_scores(
        network=model,
        base_policy=base_policy,
        obs=obs,
        selection_window=1,
        bin_size=env.bin_size,
        tolerance=env.tolerance,
        item_generator=gen,
        depth=0,
        num_samples=2,
        rng=torch.Generator().manual_seed(0),
        score_chunk=64,
    )
    d1 = rollout_scores(
        network=model,
        base_policy=base_policy,
        obs=obs,
        selection_window=1,
        bin_size=env.bin_size,
        tolerance=env.tolerance,
        item_generator=gen,
        depth=1,
        num_samples=2,
        rng=torch.Generator().manual_seed(0),
        score_chunk=64,
    )

    expected_reward = (0.35**3) / (0.5**3)
    assert torch.allclose(
        d0[obs.valid], torch.full_like(d0[obs.valid], expected_reward + 10.0), atol=1e-4
    )
    assert torch.allclose(
        d1[obs.valid], torch.full_like(d1[obs.valid], expected_reward), atol=1e-4
    )


def test_constant_generator_and_certainty_equivalence() -> None:
    const = ConstantGenerator((0.25, 0.25, 0.25))
    items = const.sample(4, torch.Generator().manual_seed(0))
    assert items.shape == (4, 3)
    assert items.dtype == torch.float32
    assert (items == 0.25).all()
    with pytest.raises(ValueError):
        ConstantGenerator((0.25, 0.0, 0.25))

    env = BinPackingEnv(
        batch_size=3,
        bin_size=BIN_SIZE,
        max_items=8,
        lookahead=3,
        selection_window=1,
        generator=UniformGenerator(min_size=0.15, max_size=0.35),
        seed=2,
    )
    obs = env.reset()
    torch.manual_seed(0)
    model = ValueNetwork(3, 1, width=16, feedforward_width=32)

    def base_policy(sim_obs: Observation) -> torch.Tensor:
        return greedy_actions(
            one_step_scores(model, sim_obs, env.selection_window, env.bin_size, 64)
        )

    def run(seed: int) -> torch.Tensor:
        return rollout_scores(
            network=model,
            base_policy=base_policy,
            obs=obs,
            selection_window=env.selection_window,
            bin_size=env.bin_size,
            tolerance=env.tolerance,
            item_generator=const,
            depth=2,
            num_samples=1,
            rng=torch.Generator().manual_seed(seed),
            score_chunk=64,
        )

    # Certainty equivalence draws no randomness: the seed does not matter.
    assert torch.equal(run(0), run(1))


def test_epsilon_greedy_actions(device: str) -> None:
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
    obs = env.reset()
    torch.manual_seed(0)
    model = ValueNetwork(3, 2, width=16, feedforward_width=32).to(device)
    scores = one_step_scores(model, obs, env.selection_window, env.bin_size, 64)

    def run(epsilon: float, seed: int) -> torch.Tensor:
        return epsilon_greedy_actions(
            obs, scores, epsilon, torch.Generator().manual_seed(seed)
        )

    # epsilon = 0 is greedy; epsilon = 1 is random_actions after the B-number
    # explore draw.
    assert torch.equal(run(0.0, 0), greedy_actions(scores))
    rng = torch.Generator().manual_seed(1)
    torch.rand(4, generator=rng)
    assert torch.equal(run(1.0, 1), random_actions(obs, rng))

    # Any epsilon picks valid candidates and is fixed by the seed.
    half = run(0.5, 2)
    assert torch.equal(half, run(0.5, 2))
    assert obs.valid[torch.arange(4, device=device), half].all()
    with pytest.raises(ValueError):
        run(1.5, 0)


def test_collect_policy_dataset_invariants(device: str, tmp_path: Path) -> None:
    m = 2

    def collect() -> tuple[PolicyDataset, CollectionStats, BinPackingEnv, ValueNetwork]:
        env = BinPackingEnv(
            batch_size=3,
            bin_size=BIN_SIZE,
            max_items=8,
            lookahead=3,
            selection_window=m,
            generator=UniformGenerator(min_size=0.2, max_size=0.5),
            seed=0,
            device=device,
        )
        torch.manual_seed(0)
        model = ValueNetwork(3, m, width=16, feedforward_width=32).to(device)
        # 12 steps > max_items = 8, so every bin ends an episode and restarts.
        data, stats = collect_policy_dataset(
            model,
            env,
            steps_per_bin=12,
            epsilon=0.2,
            score_chunk=64,
            rng=torch.Generator().manual_seed(0),
        )
        return data, stats, env, model

    data, stats, env, model = collect()

    # Packing: every state has at least one candidate, and both window slots
    # are used.
    assert data.num_states == 36
    assert data.offsets[0] == 0
    assert data.offsets[-1] == len(data.valid_scores)
    assert (data.offsets.diff() >= 1).all()
    assert set(data.valid_item_index.tolist()) == set(range(m))

    # Restarts: the ended episodes are counted, and the states recorded after a
    # restart start from an empty bin.
    assert stats.episodes_finished >= 3
    assert stats.mean_finished_fill is not None
    assert 0 < stats.mean_finished_fill <= 1
    assert int((data.count == 0).sum()) > 3

    # Exactness: rebuilding every state's legal candidates and scores from its
    # (boxes, count, items) gives the recorded rows, in the same order.
    boxes = data.boxes.to(device)
    count = data.count.to(device)
    items = data.items.to(device)
    candidates, valid = landed_candidates(
        boxes, count, items[:, :m], env.bin_size, env.tolerance
    )
    obs = Observation(boxes, count, items, candidates, valid)
    scores = one_step_scores(model, obs, m, env.bin_size, 64)
    pairs = valid.nonzero()
    item_index, _, _, _ = candidate_parts_from_index(pairs[:, 1], m, env.max_items)
    assert torch.equal(valid.sum(dim=1).cpu(), data.offsets.diff())
    assert torch.equal(candidates[valid].cpu(), data.valid_candidates)
    assert torch.equal(item_index.cpu(), data.valid_item_index)
    assert torch.allclose(scores[valid].cpu(), data.valid_scores, atol=1e-5)

    # Determinism and the save / load round trip.
    again, _, _, _ = collect()
    path = tmp_path / "data.pt"
    data.save(path)
    loaded = PolicyDataset.load(path)
    for field in fields(PolicyDataset):
        assert torch.equal(getattr(again, field.name), getattr(data, field.name))
        assert torch.equal(getattr(loaded, field.name), getattr(data, field.name))
