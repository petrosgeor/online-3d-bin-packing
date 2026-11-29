"""Tests for the afterstate tokens and the value network of binpack3d."""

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
from binpack3d.policy_iteration.value import AfterstateTokens, ValueNetwork

BINS = 4
MAX_ITEMS = 8
WIDTH = 16
BIN_SIZE = (1.2, 0.8, 1.0)


def afterstates(
    lookahead: int, selection_window: int, device: str = "cpu"
) -> tuple[ValueDataset, torch.Tensor]:
    """Afterstates of a short rollout with their bin size, all on ``device``."""
    env = BinPackingEnv(
        batch_size=BINS,
        bin_size=BIN_SIZE,
        max_items=MAX_ITEMS,
        lookahead=lookahead,
        selection_window=selection_window,
        generator=UniformGenerator(min_size=0.1, max_size=0.4),
        seed=0,
        device=device,
    )
    rollout = collect_rollout(env, first_valid_actions, 12, storage_device=device)
    data = value_dataset(rollout, torch.zeros(BINS, device=device))
    return data, env.bin_size


def with_boxes_permuted(data: ValueDataset) -> torch.Tensor:
    """The box lists with the packed boxes of every afterstate in a new order."""
    rng = torch.Generator().manual_seed(1)
    permuted = data.boxes.clone()
    for n in range(len(permuted)):
        count = int(data.count[n])
        order = torch.randperm(count, generator=rng)
        permuted[n, :count] = data.boxes[n, order]
    return permuted


def with_first_two_items_swapped(data: ValueDataset) -> torch.Tensor:
    swapped = data.items.clone()
    swapped[:, [0, 1]] = data.items[:, [1, 0]]
    return swapped


# --- AfterstateTokens ----------------------------------------------------------


@pytest.mark.parametrize(
    ("lookahead", "selection_window", "expected"),
    [
        (1, 1, []),
        (2, 1, [0]),
        (3, 1, [0, 1]),
        (3, 2, [0, 0]),
        (3, 3, [0, 0]),
        (5, 2, [0, 0, 1, 2]),
    ],
)
def test_waiting_time_of_every_known_item_slot(
    lookahead: int, selection_window: int, expected: list[int]
) -> None:
    tokens = AfterstateTokens(lookahead, selection_window, WIDTH)
    assert tokens.waiting_times.tolist() == expected
    assert tokens.waiting_time_embedding.num_embeddings == max(expected, default=0) + 1


def test_selection_window_outside_the_lookahead_raises() -> None:
    with pytest.raises(ValueError, match="selection_window"):
        AfterstateTokens(lookahead=3, selection_window=4)
    with pytest.raises(ValueError, match="selection_window"):
        AfterstateTokens(lookahead=3, selection_window=0)


@pytest.mark.parametrize(("lookahead", "selection_window"), [(1, 1), (3, 1), (5, 2)])
def test_token_shapes_and_padding(
    device: str, lookahead: int, selection_window: int
) -> None:
    data, bin_size = afterstates(lookahead, selection_window, device)
    module = AfterstateTokens(lookahead, selection_window, WIDTH).to(device)
    tokens, padding_mask = module(data.boxes, data.count, data.items, bin_size)

    N = len(data.count)
    assert tokens.shape == (N, MAX_ITEMS + lookahead, WIDTH)
    assert padding_mask.shape == (N, MAX_ITEMS + lookahead)
    assert padding_mask.dtype == torch.bool

    # Position 0 is the readout, then max_items boxes, then k - 1 known items.
    readout_padding = padding_mask[:, 0]
    boxes_padding = padding_mask[:, 1 : 1 + MAX_ITEMS]
    items_padding = padding_mask[:, 1 + MAX_ITEMS :]
    assert not readout_padding.any()
    row = torch.arange(MAX_ITEMS, device=device)
    assert torch.equal(boxes_padding, row[None, :] >= data.count[:, None])
    known_items = data.items[:, :-1]
    assert torch.equal(items_padding, (known_items == 0).all(dim=2))


def test_an_empty_item_slot_is_padding() -> None:
    data, bin_size = afterstates(lookahead=3, selection_window=1)
    # Near the end of a sequence the window has empty slots (zero rows).
    empty = (data.items[:, :-1] == 0).all(dim=2)
    assert empty.any() and not empty.all()

    module = AfterstateTokens(3, 1, WIDTH)
    _, padding_mask = module(data.boxes, data.count, data.items, bin_size)
    assert torch.equal(padding_mask[:, 1 + MAX_ITEMS :], empty)


def test_tokens_do_not_read_the_unknown_slot() -> None:
    data, bin_size = afterstates(lookahead=3, selection_window=1)
    module = AfterstateTokens(3, 1, WIDTH)
    tokens, padding_mask = module(data.boxes, data.count, data.items, bin_size)

    revealed = data.items.clone()
    revealed[:, -1] = 0.3
    other_tokens, other_mask = module(data.boxes, data.count, revealed, bin_size)

    assert torch.equal(other_tokens, tokens)
    assert torch.equal(other_mask, padding_mask)


def test_tokens_depend_on_sizes_as_fractions_of_the_bin() -> None:
    data, bin_size = afterstates(lookahead=3, selection_window=1)
    module = AfterstateTokens(3, 1, WIDTH)
    tokens, _ = module(data.boxes, data.count, data.items, bin_size)
    # The same packing in a bin twice as large in every direction.
    scaled, _ = module(2 * data.boxes, data.count, 2 * data.items, 2 * bin_size)
    assert torch.allclose(scaled, tokens, atol=1e-6)


def test_wrong_number_of_item_slots_raises() -> None:
    data, bin_size = afterstates(lookahead=3, selection_window=1)
    module = AfterstateTokens(3, 1, WIDTH)
    with pytest.raises(ValueError, match="item slots"):
        module(data.boxes, data.count, data.items[:, :2], bin_size)


# --- ValueNetwork --------------------------------------------------------------


def network(lookahead: int, selection_window: int) -> ValueNetwork:
    """A small network with seeded weights."""
    torch.manual_seed(0)
    return ValueNetwork(lookahead, selection_window, width=WIDTH, feedforward_width=32)


@pytest.mark.parametrize(("lookahead", "selection_window"), [(1, 1), (3, 1), (5, 2)])
def test_output_is_one_finite_float_per_afterstate(
    device: str, lookahead: int, selection_window: int
) -> None:
    data, bin_size = afterstates(lookahead, selection_window, device)
    model = network(lookahead, selection_window).to(device)
    values = model(data.boxes, data.count, data.items, bin_size)
    assert values.shape == data.target.shape
    assert values.dtype == torch.float32
    assert values.device.type == device
    assert values.isfinite().all()
    # An untrained network must still tell afterstates apart.
    assert values.std() > 1e-4


def test_one_afterstate_keeps_its_batch_dimension() -> None:
    data, bin_size = afterstates(lookahead=3, selection_window=1)
    model = network(3, 1)
    values = model(data.boxes[:1], data.count[:1], data.items[:1], bin_size)
    assert values.shape == (1,)


def test_values_ignore_the_contents_of_padded_box_rows() -> None:
    data, bin_size = afterstates(lookahead=3, selection_window=1)
    model = network(3, 1)
    values = model(data.boxes, data.count, data.items, bin_size)

    junk = data.boxes.clone()
    padded = torch.arange(MAX_ITEMS)[None, :] >= data.count[:, None]
    assert padded.any()
    junk[padded] = 0.5
    assert torch.allclose(
        model(junk, data.count, data.items, bin_size), values, atol=1e-6
    )


def test_values_ignore_the_order_of_the_packed_boxes() -> None:
    data, bin_size = afterstates(lookahead=3, selection_window=1)
    model = network(3, 1)
    values = model(data.boxes, data.count, data.items, bin_size)
    permuted = with_boxes_permuted(data)
    assert not torch.equal(permuted, data.boxes)
    assert torch.allclose(
        model(permuted, data.count, data.items, bin_size), values, atol=1e-5
    )


def test_values_see_the_order_of_items_that_must_wait() -> None:
    # With m = 1 the two known items have waiting times 0 and 1.
    data, bin_size = afterstates(lookahead=3, selection_window=1)
    model = network(3, 1)
    values = model(data.boxes, data.count, data.items, bin_size)
    swapped = with_first_two_items_swapped(data)
    changed = (swapped != data.items).any(dim=2).any(dim=1)
    assert changed.any()

    difference = (model(data.boxes, data.count, swapped, bin_size) - values).abs()
    assert (difference[changed] > 1e-4).all()
    assert (difference[~changed] < 1e-6).all()


def test_values_ignore_the_order_of_selectable_items() -> None:
    # With m = k both known items have waiting time 0.
    data, bin_size = afterstates(lookahead=3, selection_window=3)
    model = network(3, 3)
    values = model(data.boxes, data.count, data.items, bin_size)
    swapped = with_first_two_items_swapped(data)
    assert not torch.equal(swapped, data.items)
    assert torch.allclose(
        model(data.boxes, data.count, swapped, bin_size), values, atol=1e-5
    )


def test_training_and_evaluation_modes_give_the_same_values() -> None:
    data, bin_size = afterstates(lookahead=3, selection_window=1)
    model = network(3, 1)
    model.train()
    in_training = model(data.boxes, data.count, data.items, bin_size)
    model.eval()
    in_evaluation = model(data.boxes, data.count, data.items, bin_size)
    assert torch.allclose(in_training, in_evaluation, atol=1e-5)


def test_every_parameter_gets_a_gradient() -> None:
    data, bin_size = afterstates(lookahead=3, selection_window=1)
    model = network(3, 1)
    values = model(data.boxes, data.count, data.items, bin_size)
    loss = (values - data.target).pow(2).mean()
    loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert parameter.grad.abs().sum() > 0, name


def test_network_exposes_lookahead_and_selection_window() -> None:
    model = ValueNetwork(lookahead=4, selection_window=2, width=WIDTH)
    assert model.lookahead == 4
    assert model.selection_window == 2
    assert model.tokens.lookahead == 4
    assert model.tokens.selection_window == 2
