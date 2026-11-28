"""Tests for the batched 3D bin packing environment."""

from typing import Any

import pytest
import torch
from helpers3d import FixedGenerator, first_valid_actions, random_valid_actions
from torch import Tensor

from binpack3d.env.candidates import snap_to_lattice
from binpack3d.env.environment import BinPackingEnv, Observation, sequence_rng
from binpack3d.env.generators import UniformGenerator
from binpack3d.env.indexing import candidate_index_from_parts

TOLERANCE = 1e-4
HALF = TOLERANCE / 2
UNIT_BIN = (1.0, 1.0, 1.0)


def _env(
    device: str = "cpu",
    batch_size: int = 1,
    bin_size: tuple[float, float, float] = UNIT_BIN,
    max_items: int = 8,
    lookahead: int = 1,
    generator: Any = None,
    **kwargs: Any,
) -> BinPackingEnv:
    if generator is None:
        generator = UniformGenerator(min_size=0.1, max_size=0.4)
    return BinPackingEnv(
        batch_size=batch_size,
        bin_size=bin_size,
        max_items=max_items,
        lookahead=lookahead,
        generator=generator,
        device=device,
        **kwargs,
    )


def _index(
    env: BinPackingEnv, item: int, source: int, source_corner: int, box_corner: int
) -> int:
    parts = [torch.tensor(v) for v in (item, source, source_corner, box_corner)]
    return int(
        candidate_index_from_parts(
            *parts, selection_window=env.selection_window, max_items=env.max_items
        )
    )


def _assert_close(actual: Tensor, expected: list[float]) -> None:
    want = torch.tensor(expected, dtype=torch.float32, device=actual.device)
    assert torch.allclose(actual, want, rtol=0.0, atol=HALF), (
        f"got {actual.tolist()}, expected {expected}"
    )


# --- construction --------------------------------------------------------------


def test_selection_window_larger_than_lookahead_raises() -> None:
    with pytest.raises(ValueError, match="selection_window"):
        _env(lookahead=2, selection_window=3)


def test_bin_too_large_for_the_lattice_raises() -> None:
    # The largest allowed side is 2**18 * tolerance = 26.2144 m.
    _env(bin_size=(26.2144, 1.0, 1.0))
    with pytest.raises(ValueError, match="bin"):
        _env(bin_size=(26.3, 1.0, 1.0))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_items": 0},
        {"batch_size": 0},
        {"lookahead": 0},
        {"seed": -1},
        {"tolerance": 0.0},
        {"bin_size": (1.0, 0.0, 1.0)},
    ],
)
def test_invalid_parameters_raise(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        _env(**kwargs)


def test_a_bin_size_without_three_sides_raises() -> None:
    # Under pytest the type annotation rejects the pair first (TypeError);
    # without the runtime type checks the constructor's own check does. The
    # wrong size is the point of the test, so the static check is silenced.
    with pytest.raises((TypeError, ValueError)):
        _env(bin_size=(1.0, 1.0))  # pyright: ignore[reportArgumentType]


def test_use_before_reset_raises() -> None:
    env = _env()
    with pytest.raises(RuntimeError, match="reset"):
        env.step(torch.tensor([0]))
    with pytest.raises(RuntimeError, match="reset"):
        _ = env.observation
    with pytest.raises(RuntimeError, match="reset"):
        _ = env.done


# --- observation ---------------------------------------------------------------


def test_observation_shapes_and_types(device: str) -> None:
    env = _env(device, batch_size=4, max_items=50, lookahead=3)
    obs = env.reset()
    assert isinstance(obs, Observation)
    assert obs.boxes.shape == (4, 50, 6)
    assert obs.count.shape == (4,)
    assert obs.items.shape == (4, 3, 3)
    assert obs.candidates.shape == (4, 816, 6)
    assert obs.valid.shape == (4, 816)
    assert env.num_candidates == 816
    assert obs.boxes.dtype == torch.float32
    assert obs.count.dtype == torch.int64
    assert obs.items.dtype == torch.float32
    assert obs.candidates.dtype == torch.float32
    assert obs.valid.dtype == torch.bool
    for field in (obs.boxes, obs.count, obs.items, obs.candidates, obs.valid):
        assert field.device.type == device


def test_observation_subset(device: str) -> None:
    env = _env(device, batch_size=4, lookahead=2)
    obs = env.reset()
    bins = torch.tensor([2, 0], device=device)
    part = obs.subset(bins)
    assert torch.equal(part.boxes, obs.boxes[bins])
    assert torch.equal(part.count, obs.count[bins])
    assert torch.equal(part.items, obs.items[bins])
    assert torch.equal(part.candidates, obs.candidates[bins])
    assert torch.equal(part.valid, obs.valid[bins])


# --- reset ---------------------------------------------------------------------


def test_reset_of_all_bins(device: str) -> None:
    env = _env(device, batch_size=3, lookahead=2)
    obs = env.reset()
    assert obs.count.tolist() == [0, 0, 0]
    assert (obs.boxes == 0).all()
    # One selectable item, four pallet corners, one corner of the item each.
    assert obs.valid.sum(dim=1).tolist() == [4, 4, 4]
    assert not env.done.any()
    assert env.episode_index.tolist() == [0, 0, 0]


def test_the_mask_after_reset_marks_the_first_item(device: str) -> None:
    env = _env(device, generator=FixedGenerator([(0.3, 0.2, 0.1)]))
    obs = env.reset()
    expected = sorted(_index(env, 0, 0, q, q) for q in range(4))
    assert obs.valid[0].nonzero().flatten().tolist() == expected
    _assert_close(
        obs.candidates[0, _index(env, 0, 0, 0, 0)], [0.0, 0.0, 0.0, 0.3, 0.2, 0.1]
    )


def test_reset_of_some_bins_leaves_the_others(device: str) -> None:
    env = _env(device, batch_size=3, lookahead=2)
    before = env.reset()
    mask = torch.tensor([False, True, False])
    after = env.reset(mask)
    assert env.episode_index.tolist() == [0, 1, 0]
    for b in (0, 2):
        assert torch.equal(after.items[b], before.items[b])
        assert torch.equal(after.valid[b], before.valid[b])
    # Bin 1 has the items of its next episode.
    assert not torch.equal(after.items[1], before.items[1])


def test_reset_rejects_a_bad_mask() -> None:
    env = _env(batch_size=3)
    with pytest.raises(TypeError, match="mask"):
        env.reset(torch.tensor([True, False]))
    with pytest.raises(TypeError, match="mask"):
        env.reset(torch.tensor([1, 0, 1]))


# --- item sequences ------------------------------------------------------------


def test_the_generator_is_asked_for_max_items(device: str) -> None:
    generator = FixedGenerator([(0.1, 0.1, 0.1)])
    env = _env(device, batch_size=2, max_items=50, generator=generator)
    env.reset()
    assert generator.requested == [50, 50]
    assert env.sequences.shape == (2, 50, 3)


def test_item_sizes_are_snapped(device: str) -> None:
    env = _env(device, generator=FixedGenerator([(0.12345678, 0.2, 0.3)]))
    obs = env.reset()
    assert obs.items[0, 0, 0] == torch.tensor(0.1235, device=device)
    assert torch.equal(env.sequences, snap_to_lattice(env.sequences, TOLERANCE))


def test_an_item_side_that_vanishes_raises() -> None:
    env = _env(generator=FixedGenerator([(0.00001, 0.2, 0.3)]))
    with pytest.raises(ValueError, match="FixedGenerator"):
        env.reset()


def test_an_item_larger_than_the_bin_raises() -> None:
    env = _env(bin_size=(0.5, 1.0, 1.0), generator=FixedGenerator([(0.6, 0.2, 0.3)]))
    with pytest.raises(ValueError, match="FixedGenerator"):
        env.reset()


def test_an_item_as_large_as_the_bin_is_accepted() -> None:
    env = _env(bin_size=(0.5, 1.0, 1.0), generator=FixedGenerator([(0.5, 1.0, 1.0)]))
    obs = env.reset()
    assert obs.valid.any()


class _WrongShapeGenerator:
    def sample(self, num_items: int, rng: torch.Generator) -> Tensor:
        return torch.zeros(num_items, 2)


class _WrongTypeGenerator:
    def sample(self, num_items: int, rng: torch.Generator) -> Tensor:
        return torch.ones(num_items, 3, dtype=torch.float64)


@pytest.mark.parametrize("generator", [_WrongShapeGenerator(), _WrongTypeGenerator()])
def test_a_generator_with_a_wrong_table_raises(generator: Any) -> None:
    env = _env(generator=generator)
    with pytest.raises(ValueError, match="Generator"):
        env.reset()


# --- step ----------------------------------------------------------------------

ITEM_A = (0.3, 0.2, 0.1)
ITEM_B = (0.2, 0.2, 0.2)
ITEM_C = (0.1, 0.1, 0.1)
ITEM_D = (0.4, 0.1, 0.3)


def test_placing_the_first_box(device: str) -> None:
    env = _env(device, generator=FixedGenerator([ITEM_A]))
    env.reset()
    action = torch.tensor([_index(env, 0, 0, 0, 0)], device=device)
    obs, reward, done = env.step(action)
    assert obs.count.tolist() == [1]
    _assert_close(obs.boxes[0, 0], [0.0, 0.0, 0.0, 0.3, 0.2, 0.1])
    assert (obs.boxes[0, 1:] == 0).all()
    assert reward.shape == (1,)
    assert reward.dtype == torch.float32
    assert reward.tolist() == pytest.approx([0.006], rel=1e-5)
    assert done.tolist() == [False]


def test_step_returns_the_mask_of_the_new_state(device: str) -> None:
    env = _env(device, generator=FixedGenerator([ITEM_A, ITEM_B]))
    env.reset()
    obs, _, _ = env.step(torch.tensor([_index(env, 0, 0, 0, 0)], device=device))
    # The next item is B. On the pallet corner (0, 0), which is also corner 0
    # of box A, it lands on top of A.
    on_top = _index(env, 0, 0, 0, 0)
    assert obs.valid[0, on_top]
    _assert_close(obs.candidates[0, on_top], [0.0, 0.0, 0.1, 0.2, 0.2, 0.3])
    # Sources of boxes that are not placed offer nothing.
    table = obs.valid[0].reshape(1, env.max_items + 1, 4, 4)
    assert not table[:, 2:].any()


def test_a_box_keeps_its_source_slot(device: str) -> None:
    env = _env(device, generator=FixedGenerator([ITEM_A, ITEM_B, ITEM_C]))
    obs = env.reset()
    placed = []
    for _ in range(3):
        action = first_valid_actions(obs)
        placed.append(obs.candidates[0, action[0]].clone())
        obs, _, _ = env.step(action)
    assert obs.count.tolist() == [3]
    for row, box in enumerate(placed):
        assert torch.equal(obs.boxes[0, row], box)


def test_stepping_some_bins(device: str) -> None:
    env = _env(device, batch_size=3, generator=FixedGenerator([ITEM_A, ITEM_B]))
    before = env.reset()
    index = _index(env, 0, 0, 0, 0)
    bins = torch.tensor([0, 2], device=device)
    obs, reward, done = env.step(torch.tensor([index, index], device=device), bins)
    assert obs.count.tolist() == [1, 0, 1]
    assert torch.equal(obs.items[1], before.items[1])
    assert torch.equal(obs.valid[1], before.valid[1])
    assert torch.equal(obs.candidates[1], before.candidates[1])
    assert reward.shape == (3,)
    assert reward[1] == 0
    assert reward[0] > 0
    assert reward[2] > 0
    assert done.shape == (3,)


def test_actions_follow_the_order_of_the_listed_bins(device: str) -> None:
    env = _env(device, batch_size=2, generator=FixedGenerator([ITEM_A]))
    env.reset()
    # Bin 1 gets the first action (floor corner 3), bin 0 the second (corner 0).
    actions = torch.tensor(
        [_index(env, 0, 0, 3, 3), _index(env, 0, 0, 0, 0)], device=device
    )
    obs, _, _ = env.step(actions, torch.tensor([1, 0], device=device))
    _assert_close(obs.boxes[1, 0], [0.7, 0.8, 0.0, 1.0, 1.0, 0.1])
    _assert_close(obs.boxes[0, 0], [0.0, 0.0, 0.0, 0.3, 0.2, 0.1])


def test_the_visible_items_advance(device: str) -> None:
    generator = FixedGenerator([ITEM_A, ITEM_B, ITEM_C, ITEM_D])
    env = _env(device, max_items=4, lookahead=3, generator=generator)
    obs = env.reset()
    _assert_close(obs.items[0].flatten(), [*ITEM_A, *ITEM_B, *ITEM_C])
    obs, _, _ = env.step(first_valid_actions(obs))
    _assert_close(obs.items[0].flatten(), [*ITEM_B, *ITEM_C, *ITEM_D])


def test_the_sequence_runs_out(device: str) -> None:
    generator = FixedGenerator([ITEM_A, ITEM_B, ITEM_C, ITEM_D])
    env = _env(device, max_items=4, lookahead=3, generator=generator)
    obs = env.reset()
    obs, _, _ = env.step(first_valid_actions(obs))
    obs, _, _ = env.step(first_valid_actions(obs))
    # Items A and B are placed; C and D are visible; nothing is left to arrive.
    _assert_close(obs.items[0].flatten(), [*ITEM_C, *ITEM_D, 0.0, 0.0, 0.0])


def test_placing_the_second_selectable_item(device: str) -> None:
    generator = FixedGenerator([ITEM_A, ITEM_B, ITEM_C])
    env = _env(
        device, max_items=3, lookahead=2, selection_window=2, generator=generator
    )
    obs = env.reset()
    assert obs.valid.shape == (1, 2 * 16 * 4)
    # Item 1 (B) with its corner 0 on the floor corner 0.
    obs, reward, _ = env.step(torch.tensor([_index(env, 1, 0, 0, 0)], device=device))
    _assert_close(obs.boxes[0, 0], [0.0, 0.0, 0.0, 0.2, 0.2, 0.2])
    assert reward.tolist() == pytest.approx([0.008], rel=1e-5)
    # A stays visible, and C arrives in the last slot.
    _assert_close(obs.items[0].flatten(), [*ITEM_A, *ITEM_C])


def test_the_return_equals_the_fill_ratio(device: str) -> None:
    env = _env(device, batch_size=3, max_items=20, lookahead=2, seed=3)
    obs = env.reset()
    rng = torch.Generator().manual_seed(0)
    total = torch.zeros(3, device=device)
    while not env.done.all():
        active = (~env.done).nonzero().flatten()
        actions = random_valid_actions(obs.valid, rng)[active]
        obs, reward, _ = env.step(actions, active)
        total += reward
    assert torch.allclose(total, env.fill_ratio, rtol=1e-4, atol=1e-6)
    assert (env.fill_ratio > 0).all()
    assert (env.fill_ratio <= 1).all()


# --- step errors ---------------------------------------------------------------


def _snapshot(env: BinPackingEnv) -> tuple[Tensor, ...]:
    obs = env.observation
    return tuple(
        field.clone()
        for field in (obs.boxes, obs.count, obs.items, obs.candidates, obs.valid)
    )


def _assert_unchanged(env: BinPackingEnv, snapshot: tuple[Tensor, ...]) -> None:
    for before, after in zip(snapshot, _snapshot(env), strict=True):
        assert torch.equal(before, after)


def test_an_invalid_candidate_raises_and_changes_nothing(device: str) -> None:
    env = _env(device, generator=FixedGenerator([ITEM_A]))
    env.reset()
    snapshot = _snapshot(env)
    # Corner 1 of the box on the floor corner 0 would leave the floor.
    invalid = torch.tensor([_index(env, 0, 0, 0, 1)], device=device)
    with pytest.raises(ValueError, match="not valid"):
        env.step(invalid)
    _assert_unchanged(env, snapshot)


def test_one_bad_action_among_good_ones_changes_no_bin(device: str) -> None:
    env = _env(device, batch_size=3, generator=FixedGenerator([ITEM_A]))
    env.reset()
    snapshot = _snapshot(env)
    good, bad = _index(env, 0, 0, 0, 0), _index(env, 0, 0, 0, 1)
    with pytest.raises(ValueError, match=r"bins \[1\]"):
        env.step(torch.tensor([good, bad, good], device=device))
    _assert_unchanged(env, snapshot)


def test_stepping_a_done_bin_raises(device: str) -> None:
    # Two cubes of side 0.6 do not fit a unit bin together.
    env = _env(device, generator=FixedGenerator([(0.6, 0.6, 0.6)]))
    obs = env.reset()
    _, _, done = env.step(first_valid_actions(obs))
    assert done.tolist() == [True]
    with pytest.raises(RuntimeError, match="done"):
        env.step(torch.tensor([0], device=device))


@pytest.mark.parametrize("offset", [0, 1])
def test_an_index_out_of_range_raises(device: str, offset: int) -> None:
    env = _env(device, generator=FixedGenerator([ITEM_A]))
    env.reset()
    snapshot = _snapshot(env)
    with pytest.raises(ValueError, match="out of range"):
        env.step(torch.tensor([env.num_candidates + offset], device=device))
    with pytest.raises(ValueError, match="out of range"):
        env.step(torch.tensor([-1], device=device))
    _assert_unchanged(env, snapshot)


def test_actions_of_a_wrong_type_or_shape_raise() -> None:
    env = _env(batch_size=2, generator=FixedGenerator([ITEM_A]))
    env.reset()
    with pytest.raises(TypeError):
        env.step(torch.tensor([0.0, 0.0]))
    with pytest.raises(TypeError):
        env.step(torch.tensor([0]))  # one action for two bins
    with pytest.raises(TypeError):
        env.step(torch.tensor([[0, 0], [0, 0]]))


def test_a_bad_list_of_bins_raises() -> None:
    env = _env(batch_size=3, generator=FixedGenerator([ITEM_A]))
    env.reset()
    index = _index(env, 0, 0, 0, 0)
    with pytest.raises(ValueError, match="empty"):
        env.step(torch.zeros(0, dtype=torch.int64), torch.zeros(0, dtype=torch.int64))
    with pytest.raises(ValueError, match="twice"):
        env.step(torch.tensor([index, index]), torch.tensor([1, 1]))
    with pytest.raises(ValueError, match="not in"):
        env.step(torch.tensor([index]), torch.tensor([3]))


def test_reset_of_one_bin_keeps_the_boxes_of_the_others(device: str) -> None:
    env = _env(device, batch_size=3, lookahead=2, max_items=8)
    obs = env.reset()
    before, _, _ = env.step(first_valid_actions(obs))
    assert before.count.tolist() == [1, 1, 1]
    after = env.reset(torch.tensor([False, True, False]))
    assert after.count.tolist() == [1, 0, 1]
    assert (after.boxes[1] == 0).all()
    for b in (0, 2):
        assert torch.equal(after.boxes[b], before.boxes[b])
        assert torch.equal(after.items[b], before.items[b])
        assert torch.equal(after.candidates[b], before.candidates[b])
        assert torch.equal(after.valid[b], before.valid[b])
    assert env.episode_index.tolist() == [0, 1, 0]


# --- end of an episode ---------------------------------------------------------


def test_a_bin_is_done_when_no_item_fits(device: str) -> None:
    # Two cubes of side 0.6 do not fit a unit bin: not side by side (1.2 > 1)
    # and not stacked (1.2 > 1).
    env = _env(device, max_items=8, generator=FixedGenerator([(0.6, 0.6, 0.6)]))
    obs = env.reset()
    assert not env.done.any()
    obs, _, done = env.step(first_valid_actions(obs))
    assert done.tolist() == [True]
    assert not obs.valid.any()
    # The box list is not full: the bin ended because nothing fits.
    assert obs.count.tolist() == [1]
    assert obs.count[0] < env.max_items


def test_a_bin_is_done_when_the_box_list_is_full(device: str) -> None:
    env = _env(device, max_items=2, generator=FixedGenerator([ITEM_C]))
    obs = env.reset()
    obs, _, done = env.step(first_valid_actions(obs))
    assert done.tolist() == [False]
    obs, _, done = env.step(first_valid_actions(obs))
    assert done.tolist() == [True]
    assert not obs.valid.any()
    assert obs.count.tolist() == [env.max_items]


def test_a_bin_with_a_valid_candidate_is_not_done(device: str) -> None:
    env = _env(device, batch_size=2, max_items=8, generator=FixedGenerator([ITEM_C]))
    obs = env.reset()
    for _ in range(3):
        assert torch.equal(env.done, ~obs.valid.any(dim=1))
        assert not env.done.any()
        obs, _, _ = env.step(first_valid_actions(obs))


def test_a_done_bin_restarts_with_reset(device: str) -> None:
    env = _env(device, batch_size=2, generator=FixedGenerator([(0.6, 0.6, 0.6)]))
    obs = env.reset()
    _, _, done = env.step(first_valid_actions(obs)[:1], torch.tensor([0]))
    assert done.tolist() == [True, False]
    obs = env.reset(done.cpu())
    assert obs.count.tolist() == [0, 0]
    assert not env.done.any()
    assert env.episode_index.tolist() == [1, 0]


# --- reproducible item sequences -----------------------------------------------


def test_same_seed_gives_the_same_sequences(device: str) -> None:
    first = _env(device, batch_size=3, seed=5)
    second = _env(device, batch_size=3, seed=5)
    first.reset()
    second.reset()
    assert torch.equal(first.sequences, second.sequences)
    other = _env(device, batch_size=3, seed=6)
    other.reset()
    assert not torch.equal(first.sequences, other.sequences)
    # Different bins get different sequences.
    assert not torch.equal(first.sequences[0], first.sequences[1])


def test_sequences_do_not_depend_on_the_lookahead_or_the_window() -> None:
    narrow = _env(batch_size=2, lookahead=1, seed=5)
    wide = _env(batch_size=2, lookahead=4, selection_window=2, seed=5)
    narrow.reset()
    wide.reset()
    assert torch.equal(narrow.sequences, wide.sequences)


def test_a_sequence_depends_only_on_seed_bin_and_episode() -> None:
    generator = UniformGenerator(min_size=0.1, max_size=0.4)
    env = _env(batch_size=3, max_items=6, generator=generator, seed=9)
    env.reset()
    # Bin 2 is reset twice more, and bin 0 once, in a different order.
    env.reset(torch.tensor([False, False, True]))
    env.reset(torch.tensor([True, False, True]))
    assert env.episode_index.tolist() == [1, 0, 2]
    for b, episode in enumerate([1, 0, 2]):
        drawn = generator.sample(6, sequence_rng(9, b, episode, shared=False))
        assert torch.equal(env.sequences[b], snap_to_lattice(drawn, TOLERANCE))


def test_actions_do_not_change_the_sequences(device: str) -> None:
    env = _env(device, batch_size=2, max_items=10, seed=4)
    obs = env.reset()
    before = env.sequences.clone()
    for _ in range(3):
        obs, _, _ = env.step(first_valid_actions(obs))
    assert torch.equal(env.sequences, before)


def test_shared_items_give_every_bin_the_same_sequence(device: str) -> None:
    env = _env(device, batch_size=3, shared_items=True, seed=2)
    env.reset()
    assert torch.equal(env.sequences[0], env.sequences[1])
    assert torch.equal(env.sequences[0], env.sequences[2])


# --- whole episodes ------------------------------------------------------------


def _random_rollout_env(device: str, seed: int) -> BinPackingEnv:
    return _env(
        device,
        batch_size=6,
        bin_size=(1.2, 0.8, 1.0),
        max_items=40,
        lookahead=3,
        selection_window=2,
        generator=UniformGenerator(min_size=0.1, max_size=0.4),
        seed=seed,
    )


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_random_valid_placements_never_overlap(device: str, seed: int) -> None:
    env = _random_rollout_env(device, seed)
    obs = env.reset()
    rng = torch.Generator().manual_seed(seed)
    total = torch.zeros(env.batch_size, device=device)
    while not env.done.all():
        active = (~env.done).nonzero().flatten()
        actions = random_valid_actions(obs.valid, rng)[active]
        obs, reward, _ = env.step(actions, active)
        total += reward

    # The return of every bin is its fill ratio.
    assert torch.allclose(total, env.fill_ratio, rtol=1e-4, atol=1e-6)
    # Every stored coordinate is a lattice point.
    assert torch.equal(obs.boxes, snap_to_lattice(obs.boxes, TOLERANCE))

    bin_size = env.bin_size
    for b in range(env.batch_size):
        count = int(obs.count[b])
        assert count >= 2
        boxes = obs.boxes[b, :count]
        low, high = boxes[:, :3], boxes[:, 3:]
        # Every box has positive sides and lies inside the bin.
        assert (high - low > HALF).all()
        assert (low >= -HALF).all()
        assert (high - bin_size <= HALF).all()
        # Every pair of boxes is separated on at least one axis: the shared
        # span exceeds half a pitch on all three axes for no pair.
        span = torch.minimum(high[:, None, :], high[None, :, :]) - torch.maximum(
            low[:, None, :], low[None, :, :]
        )  # (count, count, 3)
        overlapping = (span > HALF).all(dim=2)
        overlapping.fill_diagonal_(False)
        assert not overlapping.any(), f"bin {b}: boxes overlap"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_cpu_and_gpu_agree() -> None:
    on_cpu = _random_rollout_env("cpu", seed=7)
    on_gpu = _random_rollout_env("cuda", seed=7)
    obs_cpu, obs_gpu = on_cpu.reset(), on_gpu.reset()
    rng = torch.Generator().manual_seed(7)
    steps = 0
    while not on_cpu.done.all():
        assert torch.equal(obs_cpu.valid, obs_gpu.valid.cpu())
        assert torch.allclose(
            obs_cpu.candidates, obs_gpu.candidates.cpu(), rtol=0.0, atol=HALF
        )
        active = (~on_cpu.done).nonzero().flatten()
        actions = random_valid_actions(obs_cpu.valid, rng)[active]
        obs_cpu, reward_cpu, done_cpu = on_cpu.step(actions, active)
        obs_gpu, reward_gpu, done_gpu = on_gpu.step(actions.cuda(), active.cuda())
        assert torch.equal(done_cpu, done_gpu.cpu())
        assert torch.allclose(reward_cpu, reward_gpu.cpu(), rtol=1e-5, atol=1e-8)
        assert torch.allclose(obs_cpu.boxes, obs_gpu.boxes.cpu(), rtol=0.0, atol=HALF)
        steps += 1
    assert steps > 10
    assert torch.equal(obs_cpu.valid, obs_gpu.valid.cpu())
    # The coordinates are lattice points on both devices, so they are equal.
    assert torch.equal(obs_cpu.boxes, obs_gpu.boxes.cpu())
