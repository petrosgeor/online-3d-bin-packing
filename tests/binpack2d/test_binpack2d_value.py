import pytest
import torch

from binpack2d.policy_iteration.value import ValueNetwork


def random_afterstates(
    n: int, height: int, width: int, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """n random grids and item lists in the format the network takes."""
    rng = torch.Generator().manual_seed(0)
    grid = torch.randint(0, 2, (n, height, width), generator=rng, dtype=torch.uint8)
    items = torch.randint(0, 4, (n, k, 2), generator=rng)
    return grid, items


def test_rejects_lookahead_below_one():
    with pytest.raises(ValueError):
        ValueNetwork(lookahead=0)


def test_output_is_one_float_per_afterstate(device):
    network = ValueNetwork(lookahead=3).to(device)
    grid, items = random_afterstates(5, 10, 10, k=3)
    values = network(grid.to(device), items.to(device))
    assert values.shape == (5,)
    assert values.dtype == torch.float32


def test_same_network_runs_on_other_grid_sizes():
    network = ValueNetwork(lookahead=2)
    for height, width in [(10, 10), (20, 20), (6, 9)]:
        grid, items = random_afterstates(4, height, width, k=2)
        assert network(grid, items).shape == (4,)


def test_grid_is_padded_with_a_ring_of_ones():
    # The first convolution must see the bin's walls as occupied cells.
    network = ValueNetwork(lookahead=1)
    seen = {}
    network.grid_branch[0].register_forward_hook(
        lambda module, args, output: seen.update(input=args[0])
    )
    grid = torch.zeros(2, 4, 5, dtype=torch.uint8)
    network(grid, torch.zeros(2, 1, 2, dtype=torch.int64))
    padded = seen["input"]
    assert padded.shape == (2, 1, 6, 7)
    assert (padded[:, :, 1:-1, 1:-1] == 0).all()  # the grid itself, unchanged
    assert padded.sum() == 2 * (6 * 7 - 4 * 5)  # every cell of the ring is 1


def test_every_parameter_gets_a_gradient():
    torch.manual_seed(0)
    network = ValueNetwork(lookahead=3)
    grid, items = random_afterstates(8, 10, 10, k=3)
    network(grid, items).sum().backward()
    for name, parameter in network.named_parameters():
        assert parameter.grad is not None, name
        assert parameter.grad.abs().sum() > 0, name


def test_output_depends_on_the_items():
    torch.manual_seed(0)
    network = ValueNetwork(lookahead=3)
    grid, items = random_afterstates(8, 10, 10, k=3)
    assert not torch.equal(network(grid, items), network(grid, items + 1))


def test_item_sizes_are_scaled_by_the_grid_size():
    # The same item fractions on a grid twice as large reach the items branch
    # as the same numbers.
    network = ValueNetwork(lookahead=2)
    seen = []
    network.items_branch.register_forward_hook(
        lambda module, args, output: seen.append(args[0])
    )
    items = torch.tensor([[[2, 5], [4, 0]]])
    network(torch.zeros(1, 10, 10, dtype=torch.uint8), items)
    network(torch.zeros(1, 20, 20, dtype=torch.uint8), items * 2)
    assert torch.allclose(seen[0], seen[1])
    assert torch.allclose(seen[0], torch.tensor([[[0.2, 0.5], [0.4, 0.0]]]))
