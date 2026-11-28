"""Tests for the 3D item generators."""

import pytest
import torch

from binpack3d.env.generators import ItemGenerator, UniformGenerator


def _rng(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def test_uniform_sample_shape_and_type() -> None:
    items = UniformGenerator(min_size=0.1, max_size=0.4).sample(50, _rng(0))
    assert items.shape == (50, 3)
    assert items.dtype == torch.float32
    assert items.device.type == "cpu"


def test_uniform_sides_lie_within_the_range() -> None:
    items = UniformGenerator(min_size=0.1, max_size=0.4).sample(1000, _rng(0))
    assert (items >= 0.1).all()
    assert (items <= 0.4).all()
    # The three sides are drawn independently, so they differ within an item.
    assert (items[:, 0] != items[:, 1]).any()
    assert (items[:, 1] != items[:, 2]).any()


def test_uniform_is_deterministic_given_the_rng_state() -> None:
    generator = UniformGenerator(min_size=0.1, max_size=0.4)
    assert torch.equal(generator.sample(20, _rng(7)), generator.sample(20, _rng(7)))
    assert not torch.equal(generator.sample(20, _rng(7)), generator.sample(20, _rng(8)))


def test_uniform_with_equal_bounds_gives_one_size() -> None:
    items = UniformGenerator(min_size=0.2, max_size=0.2).sample(5, _rng(0))
    assert torch.allclose(items, torch.full((5, 3), 0.2))


@pytest.mark.parametrize("min_size", [0.0, -0.1])
def test_uniform_rejects_a_non_positive_min_size(min_size: float) -> None:
    with pytest.raises(ValueError, match="min_size"):
        UniformGenerator(min_size=min_size, max_size=0.4)


def test_uniform_rejects_max_size_below_min_size() -> None:
    with pytest.raises(ValueError, match="max_size"):
        UniformGenerator(min_size=0.4, max_size=0.1)


def test_uniform_generator_satisfies_the_protocol() -> None:
    assert isinstance(UniformGenerator(min_size=0.1, max_size=0.4), ItemGenerator)
