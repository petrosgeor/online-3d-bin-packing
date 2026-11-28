"""Tests for fitting the value network to one round's dataset."""

import dataclasses

import pytest
import torch
from helpers3d import first_valid_actions

from binpack3d.env.environment import BinPackingEnv
from binpack3d.env.generators import UniformGenerator
from binpack3d.policy_iteration.collection import (
    ValueDataset,
    collect_rollout,
    value_dataset,
)
from binpack3d.policy_iteration.training import fit_value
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
