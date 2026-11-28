import pytest
import torch

from binpack2d.env.generators import CuttingGenerator, UniformGenerator


def rng(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def test_uniform_length_and_size_bounds():
    items = UniformGenerator().sample(10, 10, rng())
    assert items.shape == (100, 2) and items.dtype == torch.int64
    assert items.min() >= 1 and items.max() <= 5
    # Default bounds are per axis: H=4, W=10 gives heights <= 2, widths <= 5.
    items = UniformGenerator().sample(4, 10, rng())
    assert items[:, 0].max() <= 2 and items[:, 1].max() <= 5
    # min_size sets the length: a 10x10 bin holds at most 25 items of side >= 2.
    gen = UniformGenerator(min_size=2, max_size=4)
    assert gen.max_items(10, 10) == 25
    assert gen.sample(10, 10, rng()).min() >= 2
    assert torch.equal(UniformGenerator().sample(1, 1, rng()), torch.tensor([[1, 1]]))


def test_generators_reject_bad_arguments():
    with pytest.raises(ValueError):
        UniformGenerator(min_size=0)
    with pytest.raises(ValueError):
        UniformGenerator(min_size=3, max_size=2)
    with pytest.raises(ValueError):
        UniformGenerator(max_size=11).sample(10, 10, rng())
    with pytest.raises(ValueError):
        CuttingGenerator(num_items=0)
    with pytest.raises(ValueError):
        CuttingGenerator(num_items=3, min_side=0)


def test_same_seed_gives_same_sequence():
    for gen in (UniformGenerator(), CuttingGenerator(num_items=8)):
        assert torch.equal(gen.sample(6, 9, rng(7)), gen.sample(6, 9, rng(7)))


@pytest.mark.parametrize("seed", range(5))
def test_cut_tiles_the_bin_and_sample_is_the_shuffled_cut(seed):
    gen = CuttingGenerator(num_items=12)
    pieces = gen.cut(7, 11, rng(seed))
    assert len(pieces) == 12
    cover = torch.zeros(7, 11, dtype=torch.int64)
    for top, left, h, w in pieces:
        cover[top : top + h, left : left + w] += 1
    assert torch.equal(cover, torch.ones(7, 11, dtype=torch.int64))
    sample = gen.sample(7, 11, rng(seed))
    assert sorted(map(tuple, sample.tolist())) == sorted((h, w) for *_, h, w in pieces)


def test_cut_limits():
    pieces = CuttingGenerator(num_items=10, min_side=2).cut(10, 10, rng())
    assert all(h >= 2 and w >= 2 for _, _, h, w in pieces)
    # A 2x2 bin cannot be cut into more than four 1x1 pieces.
    pieces = CuttingGenerator(num_items=10).cut(2, 2, rng())
    assert sorted((h, w) for _, _, h, w in pieces) == [(1, 1)] * 4
    assert CuttingGenerator(num_items=1).cut(3, 5, rng()) == [(0, 0, 3, 5)]
