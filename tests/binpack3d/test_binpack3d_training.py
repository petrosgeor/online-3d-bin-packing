"""Tests for fitting the value network and running the training loop."""

import dataclasses
import math
from pathlib import Path
from typing import Any

import pytest
import torch
from helpers3d import FixedGenerator, first_valid_actions
from torch.utils.tensorboard import SummaryWriter

from binpack3d.env.environment import BinPackingEnv
from binpack3d.env.generators import ItemGenerator, UniformGenerator
from binpack3d.evaluation import EvaluationSet
from binpack3d.policy_iteration.collection import (
    ValueDataset,
    collect_rollout,
    value_dataset,
)
from binpack3d.policy_iteration.training import fit_value, train
from binpack3d.policy_iteration.value import ValueNetwork

BINS = 4
MAX_ITEMS = 8
LOOKAHEAD = 3
WINDOW = 1


def dataset_and_bin_size() -> tuple[ValueDataset, torch.Tensor]:
    """A small dataset on the CPU, as collect_rollout stores it."""
    env = BinPackingEnv(
        batch_size=BINS,
        bin_size=(1.2, 0.8, 1.0),
        max_items=MAX_ITEMS,
        lookahead=LOOKAHEAD,
        selection_window=WINDOW,
        generator=UniformGenerator(min_size=0.1, max_size=0.4),
        seed=0,
    )
    rollout = collect_rollout(env, first_valid_actions, 12)
    return value_dataset(rollout, torch.zeros(BINS)), env.bin_size


def network(device: str = "cpu") -> ValueNetwork:
    """A small network with seeded weights."""
    torch.manual_seed(0)
    return ValueNetwork(LOOKAHEAD, WINDOW, width=16, feedforward_width=32).to(device)


def mean_squared_error(
    model: ValueNetwork, data: ValueDataset, bin_size: torch.Tensor
) -> float:
    """The error of ``model`` on the whole dataset in one call, without a step."""
    device = next(model.parameters()).device
    with torch.no_grad():
        value = model(
            data.boxes.to(device),
            data.count.to(device),
            data.items.to(device),
            bin_size.to(device),
        )
    return float(((value - data.target.to(device)) ** 2).mean())


@pytest.mark.parametrize("batch_size", [1, 7, 1000])
def test_the_loss_is_the_error_on_every_sample_once(
    device: str, batch_size: int
) -> None:
    # With a learning rate of 0 no step changes the network, so the loss of the
    # pass is the error of the unchanged network on the whole dataset.
    data, bin_size = dataset_and_bin_size()
    model = network(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    expected = mean_squared_error(model, data, bin_size)

    loss = fit_value(
        model, optimizer, data, bin_size, batch_size, torch.Generator().manual_seed(0)
    )
    assert loss == pytest.approx(expected, rel=1e-5)


def test_one_pass_changes_every_parameter(device: str) -> None:
    data, bin_size = dataset_and_bin_size()
    model = network(device)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    fit_value(model, optimizer, data, bin_size, 16, torch.Generator().manual_seed(0))

    for name, parameter in model.named_parameters():
        assert not torch.equal(parameter, before[name]), name


def test_passes_reduce_the_error(device: str) -> None:
    data, bin_size = dataset_and_bin_size()
    model = network(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    generator = torch.Generator().manual_seed(0)
    before = mean_squared_error(model, data, bin_size)

    for _ in range(30):
        fit_value(model, optimizer, data, bin_size, 16, generator)

    assert mean_squared_error(model, data, bin_size) < 0.5 * before


def test_the_same_generator_seed_gives_the_same_network(device: str) -> None:
    data, bin_size = dataset_and_bin_size()
    fitted = []
    for _ in range(2):
        model = network(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        generator = torch.Generator().manual_seed(3)
        fit_value(model, optimizer, data, bin_size, 16, generator)
        fitted.append(model.state_dict())

    for name, tensor in fitted[0].items():
        assert torch.allclose(tensor, fitted[1][name], atol=1e-6), name


def test_a_batch_size_below_one_raises() -> None:
    data, bin_size = dataset_and_bin_size()
    model = network()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    with pytest.raises(ValueError, match="batch_size"):
        fit_value(model, optimizer, data, bin_size, 0, torch.Generator())


def test_an_empty_dataset_raises() -> None:
    data, bin_size = dataset_and_bin_size()
    empty = dataclasses.replace(
        data,
        boxes=data.boxes[:0],
        count=data.count[:0],
        items=data.items[:0],
        target=data.target[:0],
    )
    model = network()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    with pytest.raises(ValueError, match="empty"):
        fit_value(model, optimizer, empty, bin_size, 16, torch.Generator())


# --- train ---------------------------------------------------------------------


class RecordingWriter(SummaryWriter):
    """A SummaryWriter that keeps logged scalars in memory instead of on disk."""

    def __init__(self) -> None:
        self.scalars: dict[str, list[tuple[int, float]]] = {}

    def add_scalar(
        self,
        tag: str,
        scalar_value: Any,
        global_step: int | None = None,
        walltime: float | None = None,
        new_style: bool = False,
        double_precision: bool = False,
    ) -> None:
        assert global_step is not None
        self.scalars.setdefault(tag, []).append((global_step, float(scalar_value)))


def training_env(
    device: str = "cpu",
    *,
    max_items: int = MAX_ITEMS,
    lookahead: int = LOOKAHEAD,
    selection_window: int = WINDOW,
    generator: ItemGenerator | None = None,
    bin_size: tuple[float, float, float] = (1.2, 0.8, 1.0),
) -> BinPackingEnv:
    return BinPackingEnv(
        batch_size=BINS,
        bin_size=bin_size,
        max_items=max_items,
        lookahead=lookahead,
        selection_window=selection_window,
        generator=generator or UniformGenerator(min_size=0.2, max_size=0.5),
        seed=0,
        device=device,
    )


def small_eval_set(
    *,
    max_items: int = MAX_ITEMS,
    generator: ItemGenerator | None = None,
    bin_size: tuple[float, float, float] = (1.2, 0.8, 1.0),
) -> EvaluationSet:
    return EvaluationSet(
        bin_size=bin_size,
        max_items=max_items,
        generator=generator or UniformGenerator(min_size=0.2, max_size=0.5),
        seed=100,
        num_bins=3,
        episodes_per_bin=2,
    )


def test_train_updates_weights_and_logs_scalars_on_expected_steps(
    device: str,
) -> None:
    env = training_env(device)
    model = network(device)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    writer = RecordingWriter()

    train(
        network=model,
        optimizer=optimizer,
        env=env,
        eval_set=small_eval_set(),
        rounds=3,
        steps_per_bin=10,
        batch_size=16,
        eval_every=2,
        chunk_size=64,
        generator=torch.Generator().manual_seed(0),
        writer=writer,
    )

    for name, parameter in model.named_parameters():
        assert not torch.equal(parameter, before[name]), name

    # Evaluated at rounds 0, 2, and after the final round (3).
    for tag in ("eval/fill", "eval/full_list"):
        steps = [step for step, _ in writer.scalars[tag]]
        assert steps == [0, 2, 3]
    for _, fill in writer.scalars["eval/fill"]:
        assert 0.0 < fill <= 1.0
    for _, share in writer.scalars["eval/full_list"]:
        assert 0.0 <= share <= 1.0

    # Training scalars logged once per round (0, 1, 2).
    for tag in ("train/loss", "train/target_mean", "train/target_variance"):
        entries = writer.scalars[tag]
        assert [step for step, _ in entries] == [0, 1, 2]
        assert all(math.isfinite(value) for _, value in entries)


def test_train_logs_full_list_share_for_full_box_lists() -> None:
    # Small cubes always fit, so every episode fills the 4-box list.
    cubes = FixedGenerator([(0.1, 0.1, 0.1)])
    env = training_env(max_items=4, generator=cubes, bin_size=(1.0, 1.0, 1.0))
    eval_set = small_eval_set(max_items=4, generator=cubes, bin_size=(1.0, 1.0, 1.0))
    model = network()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    writer = RecordingWriter()

    train(
        network=model,
        optimizer=optimizer,
        env=env,
        eval_set=eval_set,
        rounds=2,
        steps_per_bin=8,
        batch_size=16,
        eval_every=1,
        chunk_size=64,
        generator=torch.Generator().manual_seed(0),
        writer=writer,
    )

    assert [value for _, value in writer.scalars["eval/full_list"]] == [1.0, 1.0, 1.0]
    assert [value for _, value in writer.scalars["train/full_list"]] == [1.0, 1.0]


def test_train_skips_train_full_list_when_no_episode_finishes() -> None:
    # Each episode needs 10 small cubes to finish, so 3 steps complete none.
    cubes = FixedGenerator([(0.1, 0.1, 0.1)])
    env = training_env(max_items=10, generator=cubes, bin_size=(1.0, 1.0, 1.0))
    eval_set = small_eval_set(max_items=10, generator=cubes, bin_size=(1.0, 1.0, 1.0))
    model = network()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    writer = RecordingWriter()

    train(
        network=model,
        optimizer=optimizer,
        env=env,
        eval_set=eval_set,
        rounds=2,
        steps_per_bin=3,
        batch_size=16,
        eval_every=2,
        chunk_size=64,
        generator=torch.Generator().manual_seed(0),
        writer=writer,
    )

    assert "train/full_list" not in writer.scalars
    assert len(writer.scalars["train/loss"]) == 2


def test_train_is_deterministic_for_the_same_seeds(device: str) -> None:
    trained = []
    for _ in range(2):
        env = training_env(device)
        model = network(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        train(
            network=model,
            optimizer=optimizer,
            env=env,
            eval_set=small_eval_set(),
            rounds=2,
            steps_per_bin=8,
            batch_size=16,
            eval_every=2,
            chunk_size=64,
            generator=torch.Generator().manual_seed(5),
            writer=RecordingWriter(),
        )
        trained.append(model.state_dict())

    for name, tensor in trained[0].items():
        assert torch.allclose(tensor, trained[1][name], atol=1e-6), name


def test_train_supports_eval_set_with_different_bin_size() -> None:
    env = training_env(bin_size=(1.2, 0.8, 1.0))
    eval_set = small_eval_set(bin_size=(2.0, 1.5, 1.0))
    model = network()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    writer = RecordingWriter()

    train(
        network=model,
        optimizer=optimizer,
        env=env,
        eval_set=eval_set,
        rounds=1,
        steps_per_bin=6,
        batch_size=16,
        eval_every=1,
        chunk_size=64,
        generator=torch.Generator().manual_seed(0),
        writer=writer,
    )

    for _, fill in writer.scalars["eval/fill"]:
        assert 0.0 < fill <= 1.0


def test_train_writes_to_real_summary_writer(tmp_path: Path) -> None:
    model = network()
    writer = SummaryWriter(str(tmp_path))
    try:
        train(
            network=model,
            optimizer=torch.optim.Adam(model.parameters(), lr=1e-3),
            env=training_env(),
            eval_set=small_eval_set(),
            rounds=1,
            steps_per_bin=6,
            batch_size=16,
            eval_every=1,
            chunk_size=64,
            generator=torch.Generator().manual_seed(0),
            writer=writer,
        )
    finally:
        writer.close()

    assert any(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"rounds": 0}, "rounds"),
        ({"steps_per_bin": 0}, "steps_per_bin"),
        ({"batch_size": 0}, "batch_size"),
        ({"eval_every": 0}, "eval_every"),
        ({"chunk_size": 0}, "chunk_size"),
    ],
)
def test_train_rejects_non_positive_arguments(
    override: dict[str, int], match: str
) -> None:
    model = network()
    kwargs: dict[str, Any] = {
        "network": model,
        "optimizer": torch.optim.Adam(model.parameters(), lr=1e-3),
        "env": training_env(),
        "eval_set": small_eval_set(),
        "rounds": 1,
        "steps_per_bin": 4,
        "batch_size": 8,
        "eval_every": 1,
        "chunk_size": 32,
        "generator": torch.Generator(),
        "writer": RecordingWriter(),
    }
    kwargs.update(override)
    with pytest.raises(ValueError, match=match):
        train(**kwargs)


def test_train_rejects_mismatched_lookahead() -> None:
    model = ValueNetwork(lookahead=4, selection_window=1, width=16)
    with pytest.raises(ValueError, match="lookahead"):
        train(
            network=model,
            optimizer=torch.optim.Adam(model.parameters(), lr=1e-3),
            env=training_env(lookahead=3, selection_window=1),
            eval_set=small_eval_set(),
            rounds=1,
            steps_per_bin=4,
            batch_size=8,
            eval_every=1,
            chunk_size=32,
            generator=torch.Generator(),
            writer=RecordingWriter(),
        )


def test_train_rejects_mismatched_selection_window() -> None:
    model = ValueNetwork(lookahead=3, selection_window=2, width=16)
    with pytest.raises(ValueError, match="selection_window"):
        train(
            network=model,
            optimizer=torch.optim.Adam(model.parameters(), lr=1e-3),
            env=training_env(lookahead=3, selection_window=1),
            eval_set=small_eval_set(),
            rounds=1,
            steps_per_bin=4,
            batch_size=8,
            eval_every=1,
            chunk_size=32,
            generator=torch.Generator(),
            writer=RecordingWriter(),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_train_rejects_mismatched_device() -> None:
    model = network("cpu")
    with pytest.raises(ValueError, match="device"):
        train(
            network=model,
            optimizer=torch.optim.Adam(model.parameters(), lr=1e-3),
            env=training_env("cuda"),
            eval_set=small_eval_set(),
            rounds=1,
            steps_per_bin=4,
            batch_size=8,
            eval_every=1,
            chunk_size=32,
            generator=torch.Generator(),
            writer=RecordingWriter(),
        )
