import torch
from jaxtyping import Bool
from torch import Tensor

from binpack2d.env.placement import valid_placements


def one_item(grid_rows: list[str], h: int, w: int) -> Bool[Tensor, "H W"]:
    """Mask for a single (h, w) item on a grid drawn as strings ('#' = occupied)."""
    grid = torch.tensor(
        [[1 if cell == "#" else 0 for cell in row] for row in grid_rows],
        dtype=torch.uint8,
    )[None]
    sizes = torch.tensor([[[h, w]]], dtype=torch.int64)
    return valid_placements(grid, sizes)[0, 0]


def brute_force(grid: Tensor, sizes: Tensor) -> Tensor:
    """Reference mask built with plain loops, one anchor at a time."""
    B, H, W = grid.shape
    m = sizes.shape[1]
    mask = torch.zeros(B, m, H, W, dtype=torch.bool)
    for b in range(B):
        for i in range(m):
            h, w = sizes[b, i].tolist()
            if h == 0 or w == 0:
                continue
            for r in range(H):
                for c in range(W):
                    if r + h <= H and c + w <= W:
                        mask[b, i, r, c] = bool(
                            grid[b, r : r + h, c : c + w].sum() == 0
                        )
    return mask


def test_empty_grid_allows_every_in_bounds_anchor():
    mask = one_item(["....."] * 4, h=2, w=3)  # H=4, W=5
    expected = torch.zeros(4, 5, dtype=torch.bool)
    expected[:3, :3] = True  # r <= 4 - 2, c <= 5 - 3
    assert torch.equal(mask, expected)


def test_one_by_two_item_excludes_last_column_on_non_square_grid():
    mask = one_item(["...."] * 3, h=1, w=2)  # H=3, W=4
    assert mask[:, :3].all() and not mask[:, 3].any()


def test_occupied_cell_blocks_overlapping_anchors():
    mask = one_item(["....", ".#..", "....", "...."], h=2, w=2)
    expected = torch.zeros(4, 4, dtype=torch.bool)
    expected[:3, :3] = True
    expected[0:2, 0:2] = False  # these anchors would cover cell (1, 1)
    assert torch.equal(mask, expected)  # 5 valid anchors


def test_padding_item_is_never_valid():
    assert not one_item(["...."] * 4, h=0, w=0).any()


def test_item_as_large_as_the_bin():
    mask = one_item(["..."] * 2, h=2, w=3)
    assert mask[0, 0] and mask.sum() == 1
    assert not one_item(["...", "..#"], h=2, w=3).any()


def test_matches_brute_force_on_random_inputs(device):
    rng = torch.Generator().manual_seed(0)
    B, H, W, m = 8, 7, 9, 3
    grid = (torch.rand(B, H, W, generator=rng) < 0.3).to(torch.uint8)
    sizes = torch.randint(0, 6, (B, m, 2), generator=rng)
    sizes[sizes[..., 0] == 0] = 0  # a zero side makes the whole item padding (0, 0)
    sizes[sizes[..., 1] == 0] = 0
    expected = brute_force(grid, sizes)
    got = valid_placements(grid.to(device), sizes.to(device)).cpu()
    assert torch.equal(got, expected)
