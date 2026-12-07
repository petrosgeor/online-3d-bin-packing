"""Core invariant and smoke tests for binpack3d."""

import functools
import json
from dataclasses import fields
from pathlib import Path

import pytest
import torch
from torch.utils.tensorboard import SummaryWriter

from binpack3d.distillation.dataset import (
    CollectionStats,
    PolicyDataset,
    collect_policy_dataset,
    epsilon_greedy_actions,
)
from binpack3d.distillation.placer_training import (
    evaluate_placer_dataset,
    gather_placer_batch,
    placer_actions,
    placer_kl_loss,
    train_placer,
)
from binpack3d.env.afterstates import candidate_afterstates
from binpack3d.env.candidates import landed_candidates, landing_heights
from binpack3d.env.environment import BinPackingEnv, Observation
from binpack3d.env.generators import ConstantGenerator, UniformGenerator
from binpack3d.env.indexing import candidate_parts_from_index
from binpack3d.env.placement import append_item
from binpack3d.evaluation import EvaluationSet, evaluate
from binpack3d.planning.lookahead import (
    box_lookahead_actions,
    box_lookahead_scores,
)
from binpack3d.planning.rollout import rollout_scores
from binpack3d.policies.placer import PlacerNetwork, load_placer
from binpack3d.policies.random import random_actions
from binpack3d.policy_iteration.acting import (
    greedy_actions,
    one_step_scores,
    placer_item_candidates,
    sequential_actions,
)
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


def _pack_item_candidates(
    obs: Observation,
    item_slot: int,
    selection_window: int,
    extra_padding: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack valid landed boxes for ``item_slot`` into ``(B, C, 6)`` + mask."""
    c_per_item = obs.valid.shape[1] // selection_window
    start = item_slot * c_per_item
    stop = start + c_per_item
    item_cands = obs.candidates[:, start:stop]
    item_valid = obs.valid[:, start:stop]

    counts = item_valid.sum(dim=1)
    max_valid = int(counts.max())
    width = max_valid + extra_padding
    B = obs.boxes.shape[0]
    packed = torch.zeros(
        (B, width, 6), dtype=obs.candidates.dtype, device=obs.boxes.device
    )
    mask = torch.zeros((B, width), dtype=torch.bool, device=obs.boxes.device)
    for b in range(B):
        valid_rows = item_cands[b][item_valid[b]]
        n_valid = len(valid_rows)
        packed[b, :n_valid] = valid_rows
        mask[b, :n_valid] = True
    return packed, mask


def test_placer_network_symmetries(device: str) -> None:
    env = BinPackingEnv(
        batch_size=3,
        bin_size=BIN_SIZE,
        max_items=8,
        lookahead=4,
        selection_window=2,
        generator=UniformGenerator(min_size=0.1, max_size=0.35),
        seed=0,
        device=device,
    )
    torch.manual_seed(0)
    model = PlacerNetwork(
        lookahead=4,
        width=16,
        num_encoder_layers=2,
        num_decoder_layers=2,
        num_heads=4,
        feedforward_width=32,
    ).to(device)

    # Empty bins (count == 0 -> n == 0): floor_token keeps attention valid.
    empty_obs = env.reset()
    empty_cands, empty_valid = _pack_item_candidates(empty_obs, 0, env.selection_window)
    active = torch.zeros(3, dtype=torch.int64, device=device)
    empty_logits = model(
        empty_obs.boxes,
        empty_obs.count,
        empty_obs.items,
        active,
        empty_cands,
        empty_valid,
        env.bin_size,
    )
    assert empty_logits.shape == empty_valid.shape
    assert empty_logits.dtype == torch.float32
    assert empty_logits[empty_valid].isfinite().all()
    assert (empty_logits[~empty_valid] == -torch.inf).all()
    empty_probs = torch.softmax(empty_logits, dim=-1)
    assert torch.allclose(
        empty_probs.sum(dim=-1), torch.ones(3, device=device), atol=1e-5
    )
    assert (empty_probs[~empty_valid] == 0).all()

    # Step into non-empty bins.
    rng = torch.Generator().manual_seed(0)
    obs = empty_obs
    for _ in range(3):
        obs, _, _ = env.step(random_actions(obs, rng))
    cands, valid = _pack_item_candidates(obs, 0, env.selection_window)

    logits = model(obs.boxes, obs.count, obs.items, active, cands, valid, env.bin_size)
    assert logits[valid].isfinite().all()
    assert (logits[~valid] == -torch.inf).all()
    probs = torch.softmax(logits, dim=-1)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(3, device=device), atol=1e-5)
    assert (probs[~valid] == 0).all()

    # Invariant to placed-box order.
    perm_rng = torch.Generator().manual_seed(1)
    perm_boxes = obs.boxes.clone()
    for b in range(3):
        c = int(obs.count[b])
        perm_boxes[b, :c] = obs.boxes[b, torch.randperm(c, generator=perm_rng)]
    assert torch.allclose(
        model(perm_boxes, obs.count, obs.items, active, cands, valid, env.bin_size)[
            valid
        ],
        logits[valid],
        atol=1e-5,
    )

    # Invariant to trailing box padding rows.
    padded_boxes = torch.cat([obs.boxes, torch.zeros_like(obs.boxes)], dim=1)
    assert torch.allclose(
        model(padded_boxes, obs.count, obs.items, active, cands, valid, env.bin_size)[
            valid
        ],
        logits[valid],
        atol=1e-5,
    )

    # Invariant to permuting all k items while tracking active_item.
    perm_items = obs.items.clone()
    tracked_active = torch.empty_like(active)
    for b in range(3):
        p = torch.randperm(4, generator=perm_rng)
        perm_items[b] = obs.items[b, p]
        tracked_active[b] = int((p == int(active[b])).nonzero().item())
    assert torch.allclose(
        model(
            obs.boxes, obs.count, perm_items, tracked_active, cands, valid, env.bin_size
        )[valid],
        logits[valid],
        atol=1e-5,
    )

    # Sensitive to which slot is marked as active_item.
    other_active = torch.ones(3, dtype=torch.int64, device=device)
    other_logits = model(
        obs.boxes, obs.count, obs.items, other_active, cands, valid, env.bin_size
    )
    assert not torch.allclose(other_logits[valid], logits[valid], atol=1e-4)

    # Equivariant to permuting candidates along C.
    cand_perm = torch.randperm(cands.shape[1], generator=perm_rng).to(device)
    perm_logits = model(
        obs.boxes,
        obs.count,
        obs.items,
        active,
        cands[:, cand_perm],
        valid[:, cand_perm],
        env.bin_size,
    )
    expected_perm = logits[:, cand_perm]
    assert (perm_logits[~valid[:, cand_perm]] == -torch.inf).all()
    assert torch.allclose(
        perm_logits[valid[:, cand_perm]], expected_perm[valid[:, cand_perm]], atol=1e-5
    )

    # Strict candidate independence: changing invalid padding or appending
    # extra invalid columns does not change valid logits.
    mut_cands = cands.clone()
    mut_cands[~valid] = 0.75
    mut_cands = torch.cat([mut_cands, torch.full((3, 4, 6), 0.5, device=device)], dim=1)
    mut_valid = torch.cat(
        [valid, torch.zeros((3, 4), dtype=torch.bool, device=device)], dim=1
    )
    mut_logits = model(
        obs.boxes, obs.count, obs.items, active, mut_cands, mut_valid, env.bin_size
    )
    assert torch.allclose(
        mut_logits[:, : cands.shape[1]][valid], logits[valid], atol=1e-5
    )

    # Strict candidate independence: changing valid candidate 0 does not affect
    # any other valid candidate's logit.
    shifted_cands = cands.clone()
    shifted_cands[:, 0] = shifted_cands[:, 0] + 0.1
    shifted_logits = model(
        obs.boxes, obs.count, obs.items, active, shifted_cands, valid, env.bin_size
    )
    other_valid = valid.clone()
    other_valid[:, 0] = False
    assert torch.allclose(shifted_logits[other_valid], logits[other_valid], atol=1e-5)

    # Identical in train and eval modes (no dropout).
    model.eval()
    eval_logits = model(
        obs.boxes, obs.count, obs.items, active, cands, valid, env.bin_size
    )
    assert torch.allclose(eval_logits[valid], logits[valid], atol=1e-5)


def test_placer_network_gradients_and_validation(device: str) -> None:
    env = BinPackingEnv(
        batch_size=3,
        bin_size=BIN_SIZE,
        max_items=8,
        lookahead=4,
        selection_window=1,
        generator=UniformGenerator(min_size=0.1, max_size=0.35),
        seed=2,
        device=device,
    )
    rng = torch.Generator().manual_seed(2)
    obs = env.reset()
    for _ in range(2):
        obs, _, _ = env.step(random_actions(obs, rng))
    cands, valid = _pack_item_candidates(obs, 0, env.selection_window)
    active = torch.zeros(3, dtype=torch.int64, device=device)

    torch.manual_seed(0)
    model = PlacerNetwork(
        lookahead=4,
        width=16,
        num_encoder_layers=2,
        num_decoder_layers=2,
        num_heads=4,
        feedforward_width=32,
    ).to(device)
    logits = model(obs.boxes, obs.count, obs.items, active, cands, valid, env.bin_size)
    log_probs = torch.log_softmax(logits, dim=-1)
    # Uniform target over valid candidates, avoiding 0 * (-inf) on padding.
    weights = valid.float() / valid.sum(dim=-1, keepdim=True).float()
    loss = (
        -torch.where(valid, weights * log_probs, torch.zeros_like(log_probs))
        .sum(dim=-1)
        .mean()
    )
    loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"missing gradient for {name}"
        assert param.grad.isfinite().all(), f"non-finite gradient for {name}"

    with pytest.raises(ValueError):
        model(
            obs.boxes,
            obs.count,
            obs.items,
            torch.tensor([-1, 0, 0], device=device),
            cands,
            valid,
            env.bin_size,
        )
    with pytest.raises(ValueError):
        model(
            obs.boxes,
            obs.count,
            obs.items,
            torch.tensor([4, 0, 0], device=device),
            cands,
            valid,
            env.bin_size,
        )
    with pytest.raises(ValueError):
        model(
            obs.boxes, obs.count, obs.items[:, :3], active, cands, valid, env.bin_size
        )
    with pytest.raises(ValueError):
        model(
            obs.boxes,
            torch.tensor([-1, 0, 0], device=device),
            obs.items,
            active,
            cands,
            valid,
            env.bin_size,
        )
    with pytest.raises(ValueError):
        PlacerNetwork(lookahead=0)
    with pytest.raises(ValueError):
        PlacerNetwork(lookahead=4, width=15, num_heads=4)
    with pytest.raises(ValueError):
        PlacerNetwork(lookahead=4, num_encoder_layers=0)
    with pytest.raises(ValueError):
        PlacerNetwork(lookahead=4, num_decoder_layers=0)


def test_placer_kl_loss(device: str) -> None:
    scores = torch.tensor(
        [[0.50, 0.50, 0.40, -torch.inf], [0.60, 0.55, 0.50, 0.45]],
        dtype=torch.float32,
        device=device,
    )
    valid = torch.tensor(
        [[True, True, True, False], [True, True, True, True]],
        dtype=torch.bool,
        device=device,
    )

    # Exact teacher distribution gives zero KL.
    temp = 0.05
    exact_logits = (scores / temp).masked_fill(~valid, -torch.inf)
    zero_kl = placer_kl_loss(exact_logits, scores, valid, temperature=temp)
    assert torch.allclose(zero_kl, torch.tensor(0.0, device=device), atol=1e-6)

    # Mismatched logits give positive KL and finite gradients without NaN on padding.
    raw = torch.zeros_like(scores, requires_grad=True)
    masked = raw.masked_fill(~valid, -torch.inf)
    loss = placer_kl_loss(masked, scores, valid, temperature=temp)
    assert float(loss.detach()) > 0.0
    loss.backward()
    assert raw.grad is not None and raw.grad.isfinite().all()
    assert float(raw.grad[0, 3]) == 0.0

    # temperature == 0: tie-split hard cross-entropy gives zero KL when tied winners
    # share the top logit and higher loss when only one tied winner is favored.
    tied_logits = torch.tensor(
        [[20.0, 20.0, -20.0, -torch.inf], [20.0, -20.0, -20.0, -20.0]],
        dtype=torch.float32,
        device=device,
    )
    assert float(placer_kl_loss(tied_logits, scores, valid, temperature=0.0)) < 1e-5
    one_hot_logits = torch.tensor(
        [[20.0, -20.0, -20.0, -torch.inf], [20.0, -20.0, -20.0, -20.0]],
        dtype=torch.float32,
        device=device,
    )
    assert float(placer_kl_loss(one_hot_logits, scores, valid, temperature=0.0)) > 1.0

    with pytest.raises(ValueError):
        placer_kl_loss(exact_logits, scores, valid, temperature=-0.1)
    bad_valid = valid.clone()
    bad_valid[0] = False
    with pytest.raises(ValueError):
        placer_kl_loss(exact_logits, scores, bad_valid, temperature=temp)


def test_placer_actions_and_batch_gathering(device: str) -> None:
    env = BinPackingEnv(
        batch_size=3,
        bin_size=BIN_SIZE,
        max_items=8,
        lookahead=4,
        selection_window=2,
        generator=UniformGenerator(min_size=0.1, max_size=0.35),
        seed=3,
        device=device,
    )
    obs = env.reset()
    torch.manual_seed(0)
    placer = PlacerNetwork(
        lookahead=4,
        width=16,
        num_encoder_layers=1,
        num_decoder_layers=1,
        num_heads=4,
        feedforward_width=32,
    ).to(device)

    for slot in (0, 1):
        actions = placer_actions(
            placer, obs, env.bin_size, item_slot=slot, selection_window=2
        )
        assert actions.shape == (3,)
        assert obs.valid[torch.arange(3, device=device), actions].all()
        decoded_item, _, _, _ = candidate_parts_from_index(
            actions, env.selection_window, env.max_items
        )
        assert (decoded_item == slot).all()

    # Stepping the environment with placer_actions works.
    next_obs, _, _ = env.step(
        placer_actions(placer, obs, env.bin_size, item_slot=1, selection_window=2)
    )
    assert (next_obs.count == 1).all()

    # Ungrouped m = 2 PolicyDataset raises when gathered into a single-item batch.
    teacher = ValueNetwork(4, 2, width=16, feedforward_width=32).to(device)
    multi_data, _ = collect_policy_dataset(
        teacher,
        env,
        steps_per_bin=2,
        epsilon=0.0,
        score_chunk=64,
        rng=torch.Generator().manual_seed(0),
    )
    with pytest.raises(ValueError):
        gather_placer_batch(multi_data, torch.arange(3), device)


def test_train_placer_smoke(device: str, tmp_path: Path) -> None:
    gen = UniformGenerator(min_size=0.15, max_size=0.4)
    train_env = BinPackingEnv(
        batch_size=3,
        bin_size=BIN_SIZE,
        max_items=8,
        lookahead=3,
        selection_window=1,
        generator=gen,
        seed=10,
        device=device,
    )
    val_env = BinPackingEnv(
        batch_size=3,
        bin_size=BIN_SIZE,
        max_items=8,
        lookahead=3,
        selection_window=1,
        generator=gen,
        seed=20,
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
    teacher = ValueNetwork(3, 1, width=16, feedforward_width=32).to(device)
    train_data, _ = collect_policy_dataset(
        teacher,
        train_env,
        steps_per_bin=6,
        epsilon=0.1,
        score_chunk=64,
        rng=torch.Generator().manual_seed(0),
    )
    val_data, _ = collect_policy_dataset(
        teacher,
        val_env,
        steps_per_bin=4,
        epsilon=0.1,
        score_chunk=64,
        rng=torch.Generator().manual_seed(1),
    )

    torch.manual_seed(0)
    placer = PlacerNetwork(
        lookahead=3,
        width=16,
        num_encoder_layers=1,
        num_decoder_layers=1,
        num_heads=4,
        feedforward_width=32,
    ).to(device)
    before = {name: p.detach().clone() for name, p in placer.named_parameters()}
    optimizer = torch.optim.AdamW(placer.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2)

    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    writer = SummaryWriter(str(tmp_path / "logs"))
    try:
        train_placer(
            network=placer,
            optimizer=optimizer,
            scheduler=scheduler,
            train_data=train_data,
            val_data=val_data,
            bin_size=train_env.bin_size,
            eval_set=eval_set,
            epochs=2,
            batch_size=8,
            temperature=0.005,
            eval_every=1,
            save_every=1,
            generator=torch.Generator().manual_seed(0),
            writer=writer,
            checkpoint_dir=ckpt_dir,
        )
    finally:
        writer.close()

    assert any(not torch.equal(p, before[n]) for n, p in placer.named_parameters())
    metrics = evaluate_placer_dataset(
        placer, val_data, train_env.bin_size, batch_size=8, temperature=0.005
    )
    assert metrics.kl >= 0.0
    assert metrics.regret >= 0.0
    assert 0.0 <= metrics.top1 <= metrics.top5 <= 1.0
    assert {p.name for p in ckpt_dir.iterdir()} == {
        "network_epoch_1.pt",
        "network_epoch_2.pt",
        "network.pt",
        "network_best.pt",
    }
    PlacerNetwork(
        lookahead=3,
        width=16,
        num_encoder_layers=1,
        num_decoder_layers=1,
        num_heads=4,
        feedforward_width=32,
    ).load_state_dict(torch.load(ckpt_dir / "network_best.pt", weights_only=True))


def test_landing_heights_trims_to_max_count(device: str) -> None:
    low_xy = torch.tensor(
        [
            [[0.0, 0.0], [0.5, 0.5], [0.1, 0.1]],
            [[0.0, 0.0], [0.15, 0.15], [0.7, 0.7]],
        ],
        device=device,
    )
    high_xy = low_xy + 0.2
    empty_boxes = torch.zeros((2, 6, 6), device=device)
    zero_count = torch.zeros(2, dtype=torch.int64, device=device)
    assert torch.equal(
        landing_heights(low_xy, high_xy, empty_boxes, zero_count, tolerance=1e-4),
        torch.zeros((2, 3), device=device),
    )

    # Non-zero heights in rows past max(count) confirm trailing rows are never read.
    boxes_tight = torch.tensor(
        [
            [[0.0, 0.0, 0.0, 0.3, 0.3, 0.4], [0.1, 0.1, 0.4, 0.25, 0.25, 0.7]],
            [[0.1, 0.1, 0.0, 0.4, 0.4, 0.3], [0.0, 0.0, 0.0, 0.5, 0.5, 0.9]],
        ],
        device=device,
    )
    boxes_padded = torch.cat(
        [boxes_tight, torch.full((2, 4, 6), 9.0, device=device)], dim=1
    )
    count = torch.tensor([2, 1], dtype=torch.int64, device=device)

    heights_padded = landing_heights(
        low_xy, high_xy, boxes_padded, count, tolerance=1e-4
    )
    heights_tight = landing_heights(low_xy, high_xy, boxes_tight, count, tolerance=1e-4)
    expected = torch.tensor([[0.7, 0.0, 0.7], [0.3, 0.3, 0.0]], device=device)
    assert torch.equal(heights_padded, heights_tight)
    assert torch.equal(heights_padded, expected)


def test_sequential_actions(device: str) -> None:
    # At selection_window = 1, sequential_actions equals greedy_actions(one_step_scores).
    gen = UniformGenerator(min_size=0.1, max_size=0.35)
    env_m1 = BinPackingEnv(
        batch_size=3,
        bin_size=BIN_SIZE,
        max_items=8,
        lookahead=4,
        selection_window=1,
        generator=gen,
        seed=5,
        device=device,
    )
    torch.manual_seed(1)
    value_m1 = ValueNetwork(4, 1, width=16, feedforward_width=32).to(device)
    placer = PlacerNetwork(
        lookahead=4,
        width=16,
        num_encoder_layers=1,
        num_decoder_layers=1,
        num_heads=4,
        feedforward_width=32,
    ).to(device)
    placer.eval()

    obs_m1 = env_m1.reset()
    rng_m1 = torch.Generator().manual_seed(5)
    for step in range(3):
        seq = sequential_actions(
            value_m1,
            placer,
            obs_m1,
            selection_window=1,
            bin_size=env_m1.bin_size,
            chunk_size=16,
        )
        joint = greedy_actions(
            one_step_scores(value_m1, obs_m1, 1, env_m1.bin_size, chunk_size=16)
        )
        assert torch.equal(seq, joint)
        if step < 2:
            obs_m1, _, _ = env_m1.step(random_actions(obs_m1, rng_m1))

    # Multi-item window (k = 4, m = 3): invariance to chunk_size and match to explicit Stage 1+2.
    env = BinPackingEnv(
        batch_size=4,
        bin_size=BIN_SIZE,
        max_items=8,
        lookahead=4,
        selection_window=3,
        generator=gen,
        seed=7,
        device=device,
    )
    obs = env.reset()
    rng = torch.Generator().manual_seed(7)
    for _ in range(2):
        obs, _, _ = env.step(random_actions(obs, rng))

    torch.manual_seed(2)
    value = ValueNetwork(4, 3, width=16, feedforward_width=32).to(device)

    actions_small_chunk = sequential_actions(
        value, placer, obs, selection_window=3, bin_size=env.bin_size, chunk_size=2
    )
    actions_large_chunk = sequential_actions(
        value, placer, obs, selection_window=3, bin_size=env.bin_size, chunk_size=1024
    )
    assert actions_small_chunk.shape == (4,)
    assert torch.equal(actions_small_chunk, actions_large_chunk)
    assert obs.valid[torch.arange(4, device=device), actions_large_chunk].all()

    # Invert placer logits so Stage 1 proposes poor placements, confirming Stage 2 refines them.
    with torch.no_grad():
        placer.logit_head.weight.neg_()
        placer.logit_head.bias.neg_()

    actual = sequential_actions(
        value, placer, obs, selection_window=3, bin_size=env.bin_size, chunk_size=32
    )
    all_scores = one_step_scores(value, obs, 3, env.bin_size, chunk_size=64)
    c_item = obs.valid.shape[1] // 3
    slot_scores = all_scores.reshape(4, 3, c_item)
    expected_actions = torch.empty(4, dtype=torch.int64, device=device)
    refined_bins = 0
    for b in range(4):
        single = obs.subset(torch.tensor([b], device=device))
        best_stage1_score = -torch.inf
        best_slot = -1
        proposed_for_best = -1
        for slot in range(3):
            if not single.valid.reshape(3, c_item)[slot].any():
                continue
            cand = int(
                placer_actions(
                    placer, single, env.bin_size, item_slot=slot, selection_window=3
                )[0]
            )
            score = float(all_scores[b, cand])
            if score > best_stage1_score:
                best_stage1_score = score
                best_slot = slot
                proposed_for_best = cand
        best_local = int(slot_scores[b, best_slot].argmax())
        expected_actions[b] = best_slot * c_item + best_local
        if expected_actions[b] != proposed_for_best:
            assert float(all_scores[b, expected_actions[b]]) > best_stage1_score
            refined_bins += 1
    assert torch.equal(actual, expected_actions)
    assert refined_bins >= 1

    # Infeasible item handling: mask slot 0 to infeasible while slots 1..2 stay valid.
    masked_valid = obs.valid.clone().reshape(4, 3, c_item)
    masked_valid[:, 0, :] = False
    obs_infeasible = Observation(
        boxes=obs.boxes,
        count=obs.count,
        items=obs.items,
        candidates=obs.candidates,
        valid=masked_valid.reshape(4, 3 * c_item),
    )
    infeasible_actions = sequential_actions(
        value,
        placer,
        obs_infeasible,
        selection_window=3,
        bin_size=env.bin_size,
        chunk_size=4,
    )
    assert obs_infeasible.valid[
        torch.arange(4, device=device), infeasible_actions
    ].all()
    chosen_slots, _, _, _ = candidate_parts_from_index(
        infeasible_actions, 3, env.max_items
    )
    assert (chosen_slots != 0).all()

    # Input validation.
    with pytest.raises(ValueError):
        sequential_actions(value, placer, obs, 3, env.bin_size, chunk_size=0)
    with pytest.raises(ValueError):
        sequential_actions(value, placer, obs, 0, env.bin_size, chunk_size=4)
    with pytest.raises(ValueError):
        sequential_actions(value, placer, obs, 5, env.bin_size, chunk_size=4)
    wrong_placer = PlacerNetwork(lookahead=3, width=16, feedforward_width=32).to(device)
    with pytest.raises(ValueError):
        sequential_actions(value, wrong_placer, obs, 3, env.bin_size, chunk_size=4)
    none_valid = obs.valid.clone()
    none_valid[1] = False
    obs_empty = Observation(
        boxes=obs.boxes,
        count=obs.count,
        items=obs.items,
        candidates=obs.candidates,
        valid=none_valid,
    )
    with pytest.raises(ValueError):
        sequential_actions(value, placer, obs_empty, 3, env.bin_size, chunk_size=4)


def test_train_with_placer_smoke(device: str, tmp_path: Path) -> None:
    gen = UniformGenerator(min_size=0.15, max_size=0.35)
    env = BinPackingEnv(
        batch_size=3,
        bin_size=BIN_SIZE,
        max_items=8,
        lookahead=4,
        selection_window=3,
        generator=gen,
        seed=11,
        device=device,
    )
    eval_set = EvaluationSet(
        bin_size=BIN_SIZE,
        max_items=8,
        generator=gen,
        seed=101,
        num_bins=3,
        episodes_per_bin=2,
    )
    torch.manual_seed(0)
    network = ValueNetwork(4, 3, width=16, feedforward_width=32).to(device)
    placer = PlacerNetwork(
        lookahead=4,
        width=16,
        num_encoder_layers=1,
        num_decoder_layers=1,
        num_heads=4,
        feedforward_width=32,
    ).to(device)
    placer.eval()
    placer.requires_grad_(False)

    net_before = {n: p.detach().clone() for n, p in network.named_parameters()}
    placer_before = {n: p.detach().clone() for n, p in placer.named_parameters()}
    optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)

    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    writer = SummaryWriter(str(tmp_path / "logs"))
    try:
        train(
            network=network,
            optimizer=optimizer,
            env=env,
            eval_set=eval_set,
            rounds=2,
            steps_per_bin=4,
            batch_size=8,
            eval_every=2,
            chunk_size=16,
            generator=torch.Generator().manual_seed(0),
            writer=writer,
            checkpoint_dir=ckpt_dir,
            save_every=2,
            placer=placer,
        )
        wrong_placer = PlacerNetwork(lookahead=3, width=16, feedforward_width=32).to(
            device
        )
        with pytest.raises(ValueError):
            train(
                network=network,
                optimizer=optimizer,
                env=env,
                eval_set=eval_set,
                rounds=1,
                steps_per_bin=2,
                batch_size=4,
                eval_every=1,
                chunk_size=16,
                generator=torch.Generator().manual_seed(0),
                writer=writer,
                placer=wrong_placer,
            )
    finally:
        writer.close()

    assert any(not torch.equal(p, net_before[n]) for n, p in network.named_parameters())
    for name, param in placer.named_parameters():
        assert torch.equal(param, placer_before[name])
        assert param.grad is None
    assert {p.name for p in ckpt_dir.iterdir()} == {"network_round_2.pt", "network.pt"}


def _oracle_box_lookahead(
    network: ValueNetwork,
    placer: PlacerNetwork,
    obs: Observation,
    selection_window: int,
    bin_size: torch.Tensor,
    tolerance: float,
    mean_item: torch.Tensor,
    depth: int,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Exact recursive Python tree oracle for certainty-equivalent box lookahead."""
    B = obs.boxes.shape[0]
    m = selection_window
    device = obs.valid.device
    c_item = obs.valid.shape[1] // m
    scores = torch.full((B, m), -torch.inf, dtype=torch.float32, device=device)
    root_candidates = torch.full((B, m), -1, dtype=torch.int64, device=device)
    zeros_1 = torch.zeros(1, dtype=torch.int64, device=device)
    dead_branches = 0

    def eval_subtree(
        s_boxes: torch.Tensor,
        s_count: torch.Tensor,
        s_items: torch.Tensor,
        cum_reward: float,
        tau: int,
    ) -> float:
        nonlocal dead_branches
        sim_items = append_item(s_items[:, :-1, :], mean_item.unsqueeze(0))
        cands, valid = landed_candidates(
            s_boxes, s_count, sim_items[:, :m], bin_size, tolerance
        )
        if not valid.any():
            dead_branches += 1
            return cum_reward
        sim_obs = Observation(s_boxes, s_count, sim_items, cands, valid)
        slot_valid = valid.reshape(m, c_item)
        best = -float("inf")
        for u in range(m):
            if not slot_valid[u].any():
                continue
            cand = placer_actions(
                placer, sim_obs, bin_size, item_slot=u, selection_window=m
            )
            nb, nc, ni, r_tau = candidate_afterstates(
                sim_obs, zeros_1, cand, m, bin_size
            )
            new_cum = cum_reward + float(r_tau[0])
            if tau == depth - 1:
                val = new_cum + float(network(nb, nc, ni, bin_size)[0])
            else:
                val = eval_subtree(nb, nc, ni, new_cum, tau + 1)
            best = max(best, val)
        return best

    with torch.no_grad():
        for b in range(B):
            single = obs.subset(torch.tensor([b], device=device))
            slot_valid = single.valid.reshape(m, c_item)
            for u0 in range(m):
                if not slot_valid[u0].any():
                    continue
                cand = placer_actions(
                    placer, single, bin_size, item_slot=u0, selection_window=m
                )
                root_candidates[b, u0] = cand[0]
                boxes, count, items, r0 = candidate_afterstates(
                    single, zeros_1, cand, m, bin_size
                )
                if depth == 1:
                    scores[b, u0] = float(
                        r0[0] + network(boxes, count, items, bin_size)[0]
                    )
                else:
                    scores[b, u0] = eval_subtree(boxes, count, items, float(r0[0]), 1)

    return scores, root_candidates, dead_branches


def test_box_lookahead(device: str) -> None:
    # 1. Exact recursive Python tree oracle for depth = 1, 2, 3 (m = 2 and m = 3).
    gen = UniformGenerator(min_size=0.15, max_size=0.35)
    mean_item = torch.full((3,), 0.25, dtype=torch.float32, device=device)

    for m in (2, 3):
        env = BinPackingEnv(
            batch_size=2,
            bin_size=BIN_SIZE,
            max_items=8,
            lookahead=3,
            selection_window=m,
            generator=gen,
            seed=10 + m,
            device=device,
        )
        obs = env.reset()
        rng = torch.Generator().manual_seed(20 + m)
        for _ in range(2):
            obs, _, _ = env.step(random_actions(obs, rng))

        torch.manual_seed(m)
        network = ValueNetwork(3, m, width=16, feedforward_width=32).to(device)
        placer = PlacerNetwork(
            lookahead=3,
            width=16,
            num_encoder_layers=1,
            num_decoder_layers=1,
            num_heads=4,
            feedforward_width=32,
        ).to(device)
        network.eval()
        placer.eval()

        scores_by_depth: dict[int, torch.Tensor] = {}
        roots_by_depth: dict[int, torch.Tensor] = {}
        actions_by_depth: dict[int, torch.Tensor] = {}

        for depth in (1, 2, 3):
            actual_scores, actual_roots = box_lookahead_scores(
                network=network,
                placer=placer,
                obs=obs,
                selection_window=m,
                bin_size=env.bin_size,
                tolerance=env.tolerance,
                mean_item=mean_item,
                depth=depth,
                score_chunk=5,
                search_chunk=3,
            )
            actual_actions = box_lookahead_actions(
                network=network,
                placer=placer,
                obs=obs,
                selection_window=m,
                bin_size=env.bin_size,
                tolerance=env.tolerance,
                mean_item=mean_item,
                depth=depth,
                score_chunk=5,
                search_chunk=3,
            )
            expected_scores, expected_roots, _ = _oracle_box_lookahead(
                network,
                placer,
                obs,
                m,
                env.bin_size,
                env.tolerance,
                mean_item,
                depth,
            )
            assert actual_scores.shape == (2, m)
            assert actual_roots.shape == (2, m)
            assert torch.equal(actual_roots, expected_roots)
            finite = expected_scores.isfinite()
            assert torch.equal(actual_scores.isfinite(), finite)
            assert torch.allclose(
                actual_scores[finite], expected_scores[finite], atol=1e-5
            )
            expected_actions = expected_roots[
                torch.arange(2, device=device), expected_scores.argmax(dim=1)
            ]
            assert torch.equal(actual_actions, expected_actions)

            scores_by_depth[depth] = actual_scores
            roots_by_depth[depth] = actual_roots
            actions_by_depth[depth] = actual_actions

        # Multi-step scores genuinely differ from depth = 1.
        finite_m = scores_by_depth[1].isfinite()
        assert not torch.allclose(
            scores_by_depth[2][finite_m], scores_by_depth[1][finite_m], atol=1e-4
        )
        assert not torch.allclose(
            scores_by_depth[3][finite_m], scores_by_depth[2][finite_m], atol=1e-4
        )

        # Depth 1 matches Stage 1 of sequential_actions.
        seq_actions = sequential_actions(
            network,
            placer,
            obs,
            selection_window=m,
            bin_size=env.bin_size,
            chunk_size=5,
        )
        seq_slots, _, _, _ = candidate_parts_from_index(seq_actions, m, env.max_items)
        d1_slots, _, _, _ = candidate_parts_from_index(
            actions_by_depth[1], m, env.max_items
        )
        assert torch.equal(d1_slots, seq_slots)
        all_one_step = one_step_scores(network, obs, m, env.bin_size, chunk_size=16)
        assert torch.allclose(
            scores_by_depth[1][finite_m],
            all_one_step.gather(1, roots_by_depth[1].clamp_min(0))[finite_m],
            atol=1e-5,
        )

        # 2. Chunk-size invariance at depth = 2 and depth = 3 (with m = 3).
        if m == 3:
            for depth in (2, 3):
                small_scores, small_roots = box_lookahead_scores(
                    network=network,
                    placer=placer,
                    obs=obs,
                    selection_window=m,
                    bin_size=env.bin_size,
                    tolerance=env.tolerance,
                    mean_item=mean_item,
                    depth=depth,
                    score_chunk=2,
                    search_chunk=1,
                )
                large_scores, large_roots = box_lookahead_scores(
                    network=network,
                    placer=placer,
                    obs=obs,
                    selection_window=m,
                    bin_size=env.bin_size,
                    tolerance=env.tolerance,
                    mean_item=mean_item,
                    depth=depth,
                    score_chunk=1024,
                    search_chunk=64,
                )
                small_actions = box_lookahead_actions(
                    network=network,
                    placer=placer,
                    obs=obs,
                    selection_window=m,
                    bin_size=env.bin_size,
                    tolerance=env.tolerance,
                    mean_item=mean_item,
                    depth=depth,
                    score_chunk=2,
                    search_chunk=1,
                )
                large_actions = box_lookahead_actions(
                    network=network,
                    placer=placer,
                    obs=obs,
                    selection_window=m,
                    bin_size=env.bin_size,
                    tolerance=env.tolerance,
                    mean_item=mean_item,
                    depth=depth,
                    score_chunk=1024,
                    search_chunk=64,
                )
                assert torch.equal(small_roots, large_roots)
                assert torch.equal(small_scores.isfinite(), large_scores.isfinite())
                assert torch.allclose(
                    small_scores[small_scores.isfinite()],
                    large_scores[large_scores.isfinite()],
                    atol=1e-5,
                )
                assert torch.equal(small_actions, large_actions)

    # 3. Crafted decision separation: depth = 2 flips the chosen root item vs depth = 1.
    unit_bin = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32, device=device)
    zero_net = ValueNetwork(3, 2, width=16, feedforward_width=32).to(device)
    with torch.no_grad():
        zero_net.value_head.weight.zero_()
        zero_net.value_head.bias.zero_()
    placer_m2 = PlacerNetwork(
        lookahead=3,
        width=16,
        num_encoder_layers=1,
        num_decoder_layers=1,
        num_heads=4,
        feedforward_width=32,
    ).to(device)
    placer_m2.eval()

    sep_boxes = torch.zeros((1, 8, 6), dtype=torch.float32, device=device)
    sep_count = torch.zeros(1, dtype=torch.int64, device=device)
    sep_items = torch.tensor(
        [[[0.55, 1.0, 1.0], [0.35, 1.0, 1.0], [0.65, 1.0, 1.0]]],
        dtype=torch.float32,
        device=device,
    )
    sep_cands, sep_valid = landed_candidates(
        sep_boxes, sep_count, sep_items[:, :2], unit_bin, 1e-4
    )
    sep_obs = Observation(sep_boxes, sep_count, sep_items, sep_cands, sep_valid)
    sep_mean = torch.tensor([0.2, 0.2, 0.2], dtype=torch.float32, device=device)

    sep_d1 = box_lookahead_actions(
        zero_net,
        placer_m2,
        sep_obs,
        2,
        unit_bin,
        1e-4,
        sep_mean,
        depth=1,
        score_chunk=8,
    )
    sep_d2 = box_lookahead_actions(
        zero_net,
        placer_m2,
        sep_obs,
        2,
        unit_bin,
        1e-4,
        sep_mean,
        depth=2,
        score_chunk=8,
    )
    assert not torch.equal(sep_d1, sep_d2)
    assert int(candidate_parts_from_index(sep_d1, 2, 8)[0].item()) == 0
    assert int(candidate_parts_from_index(sep_d2, 2, 8)[0].item()) == 1

    # 4. Early termination: dead branches record cumulative reward with no leaf V_theta.
    bias_net = ValueNetwork(3, 2, width=16, feedforward_width=32).to(device)
    with torch.no_grad():
        bias_net.value_head.weight.zero_()
        bias_net.value_head.bias.fill_(10.0)

    term_boxes = torch.zeros((2, 8, 6), dtype=torch.float32, device=device)
    term_boxes[0, 0] = torch.tensor([0.0, 0.0, 0.0, 0.5, 1.0, 1.0], device=device)
    term_count = torch.tensor([1, 0], dtype=torch.int64, device=device)
    term_items = torch.tensor(
        [
            [[0.4, 1.0, 1.0], [0.2, 1.0, 1.0], [0.3, 1.0, 1.0]],
            [[0.2, 1.0, 1.0], [0.2, 1.0, 1.0], [0.2, 1.0, 1.0]],
        ],
        dtype=torch.float32,
        device=device,
    )
    term_mean = torch.tensor([0.25, 1.0, 1.0], dtype=torch.float32, device=device)
    term_cands, term_valid = landed_candidates(
        term_boxes, term_count, term_items[:, :2], unit_bin, 1e-4
    )
    term_obs = Observation(term_boxes, term_count, term_items, term_cands, term_valid)

    # Confirm depth-1 continuation after root slot 0 in bin 0 has zero legal placements.
    _, _, root_cands_term = placer_item_candidates(
        placer_m2, term_obs, selection_window=2, bin_size=unit_bin, chunk_size=4
    )
    b0_slot0_cand = root_cands_term[0:1]
    b0_after_boxes, b0_after_count, b0_after_items, _ = candidate_afterstates(
        term_obs,
        torch.zeros(1, dtype=torch.int64, device=device),
        b0_slot0_cand,
        2,
        unit_bin,
    )
    b0_sim_items = append_item(b0_after_items[:, :-1, :], term_mean.unsqueeze(0))
    _, b0_sim_valid = landed_candidates(
        b0_after_boxes, b0_after_count, b0_sim_items[:, :2], unit_bin, 1e-4
    )
    assert not b0_sim_valid.any(dim=1).all()

    for depth in (2, 3):
        actual_scores, actual_roots = box_lookahead_scores(
            network=bias_net,
            placer=placer_m2,
            obs=term_obs,
            selection_window=2,
            bin_size=unit_bin,
            tolerance=1e-4,
            mean_item=term_mean,
            depth=depth,
            score_chunk=2,
            search_chunk=1,
        )
        expected_scores, expected_roots, dead_branches = _oracle_box_lookahead(
            bias_net,
            placer_m2,
            term_obs,
            2,
            unit_bin,
            1e-4,
            term_mean,
            depth,
        )
        assert dead_branches >= 1
        assert torch.equal(actual_roots, expected_roots)
        assert torch.allclose(actual_scores, expected_scores, atol=1e-5)
        # Bin 0 slot 0 terminates at tau = 1 with exact cumulative reward 0.4 (no +10.0 leaf V).
        assert torch.allclose(
            actual_scores[0, 0], torch.tensor(0.4, device=device), atol=1e-5
        )
        # Bin 0 slot 1 reaches leaf at depth = 2 (0.5 + 10.0), dies at tau = 2 at depth = 3 (0.5).
        expected_slot1 = 10.5 if depth == 2 else 0.5
        assert torch.allclose(
            actual_scores[0, 1], torch.tensor(expected_slot1, device=device), atol=1e-5
        )
        # Bin 1 stays alive through all depths and adds leaf V = 10.0.
        assert float(actual_scores[1, 0]) > 10.0

    # 5. placer_item_candidates M == 0 edge case + input validation.
    empty_valid_obs = Observation(
        boxes=term_obs.boxes,
        count=term_obs.count,
        items=term_obs.items,
        candidates=term_obs.candidates,
        valid=torch.zeros_like(term_obs.valid),
    )
    eb, es, ec = placer_item_candidates(placer_m2, empty_valid_obs, 2, unit_bin, 4)
    assert len(eb) == 0 and len(es) == 0 and len(ec) == 0
    assert (
        eb.dtype == torch.int64 and es.dtype == torch.int64 and ec.dtype == torch.int64
    )
    assert str(eb.device).startswith(device)

    with pytest.raises(ValueError, match="depth"):
        box_lookahead_scores(
            bias_net, placer_m2, term_obs, 2, unit_bin, 1e-4, term_mean, 0, 4, 4
        )
    with pytest.raises(ValueError, match="search_chunk"):
        box_lookahead_scores(
            bias_net, placer_m2, term_obs, 2, unit_bin, 1e-4, term_mean, 2, 4, 0
        )
    with pytest.raises(ValueError, match="score_chunk"):
        box_lookahead_scores(
            bias_net, placer_m2, term_obs, 2, unit_bin, 1e-4, term_mean, 2, 0, 4
        )
    with pytest.raises(ValueError, match="tolerance"):
        box_lookahead_scores(
            bias_net, placer_m2, term_obs, 2, unit_bin, 0.0, term_mean, 2, 4, 4
        )

    wrong_placer = PlacerNetwork(
        lookahead=2,
        width=16,
        num_encoder_layers=1,
        num_decoder_layers=1,
        num_heads=4,
        feedforward_width=32,
    ).to(device)
    with pytest.raises(ValueError, match="placer has lookahead"):
        box_lookahead_scores(
            bias_net, wrong_placer, term_obs, 2, unit_bin, 1e-4, term_mean, 2, 4, 4
        )

    wrong_net = ValueNetwork(3, 1, width=16, feedforward_width=32).to(device)
    with pytest.raises(ValueError, match="selection_window"):
        box_lookahead_scores(
            wrong_net, placer_m2, term_obs, 2, unit_bin, 1e-4, term_mean, 2, 4, 4
        )

    # Proper divisor candidate table width (width=2 is divisible by m=2, but != candidate_count).
    narrow_obs = Observation(
        boxes=term_obs.boxes,
        count=term_obs.count,
        items=term_obs.items,
        candidates=term_obs.candidates[:, :2],
        valid=term_obs.valid[:, :2],
    )
    with pytest.raises(ValueError, match="candidate table width"):
        box_lookahead_scores(
            bias_net, placer_m2, narrow_obs, 2, unit_bin, 1e-4, term_mean, 2, 4, 4
        )
    with pytest.raises(ValueError, match="candidate table width"):
        placer_item_candidates(placer_m2, narrow_obs, 2, unit_bin, 4)

    one_invalid_valid = term_obs.valid.clone()
    one_invalid_valid[1] = False
    one_invalid_obs = Observation(
        boxes=term_obs.boxes,
        count=term_obs.count,
        items=term_obs.items,
        candidates=term_obs.candidates,
        valid=one_invalid_valid,
    )
    with pytest.raises(ValueError, match="no valid candidate"):
        box_lookahead_actions(
            bias_net, placer_m2, one_invalid_obs, 2, unit_bin, 1e-4, term_mean, 2, 4, 4
        )


def test_load_placer(device: str, tmp_path: Path) -> None:
    torch.manual_seed(0)
    placer = PlacerNetwork(
        lookahead=4,
        width=16,
        num_encoder_layers=1,
        num_decoder_layers=2,
        num_heads=4,
        feedforward_width=32,
    )
    ckpt_dir = tmp_path / "placer"
    ckpt_dir.mkdir()
    ckpt_path = ckpt_dir / "network_best.pt"
    torch.save(placer.state_dict(), ckpt_path)
    cfg = {
        "kind": "placer",
        "lookahead": 4,
        "bin_size": list(BIN_SIZE),
        "width": 16,
        "enc_layers": 1,
        "dec_layers": 2,
        "num_heads": 4,
        "feedforward_width": 32,
    }
    config_path = ckpt_dir / "config.json"
    config_path.write_text(json.dumps(cfg))

    loaded = load_placer(ckpt_path, lookahead=4, bin_size=BIN_SIZE, device=device)
    assert not loaded.training
    assert all(not p.requires_grad for p in loaded.parameters())
    assert str(next(loaded.parameters()).device).startswith(device)

    boxes = torch.zeros((2, 4, 6), device=device)
    count = torch.zeros(2, dtype=torch.int64, device=device)
    items = torch.full((2, 4, 3), 0.2, device=device)
    active = torch.zeros(2, dtype=torch.int64, device=device)
    cands = torch.tensor([[[0.0, 0.0, 0.0, 0.2, 0.2, 0.2]]] * 2, device=device)
    valid = torch.ones((2, 1), dtype=torch.bool, device=device)
    bin_tensor = torch.tensor(BIN_SIZE, dtype=torch.float32, device=device)
    assert torch.allclose(
        loaded(boxes, count, items, active, cands, valid, bin_tensor),
        placer.to(device).eval()(boxes, count, items, active, cands, valid, bin_tensor),
        atol=1e-6,
    )

    # Validation checks: wrong kind, lookahead, bin_size, missing files.
    config_path.write_text(json.dumps({**cfg, "kind": "value"}))
    with pytest.raises(ValueError, match="kind"):
        load_placer(ckpt_path, lookahead=4, bin_size=BIN_SIZE, device=device)

    config_path.write_text(json.dumps({k: v for k, v in cfg.items() if k != "kind"}))
    load_placer(ckpt_path, lookahead=4, bin_size=BIN_SIZE, device=device)

    with pytest.raises(ValueError, match="lookahead"):
        load_placer(ckpt_path, lookahead=3, bin_size=BIN_SIZE, device=device)
    with pytest.raises(ValueError, match="bin_size"):
        load_placer(ckpt_path, lookahead=4, bin_size=(1.2, 0.8, 2.0), device=device)

    config_path.unlink()
    with pytest.raises(FileNotFoundError, match="config"):
        load_placer(ckpt_path, lookahead=4, bin_size=BIN_SIZE, device=device)
    with pytest.raises(FileNotFoundError, match="checkpoint"):
        load_placer(
            ckpt_dir / "missing.pt", lookahead=4, bin_size=BIN_SIZE, device=device
        )
