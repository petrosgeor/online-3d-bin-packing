"""Placements: where each item can go on each grid, and what placing one does."""

import torch
from jaxtyping import Bool, Float32, Int64, UInt8
from torch import Tensor


def valid_placements(
    grid: UInt8[Tensor, "B H W"],
    sizes: Int64[Tensor, "B m 2"],
) -> Bool[Tensor, "B m H W"]:
    """Return where each item can be placed on its bin's grid.

    ``mask[b, i, r, c]`` is true when item ``i`` of bin ``b`` fits with its
    top-left corner at ``(r, c)``: inside the grid and on free cells only. A
    ``(0, 0)`` item is padding and is never valid. A summed-area table gives the
    occupied count of every rectangle from four lookups.
    """
    B, H, W = grid.shape
    m = sizes.shape[1]
    device = grid.device

    # S has an extra zero row and column so that S[r, c] counts the occupied
    # cells in rows 0..r-1 and columns 0..c-1.
    table = torch.zeros(B, H + 1, W + 1, dtype=torch.int64, device=device)
    table[:, 1:, 1:] = (grid != 0).to(torch.int64).cumsum(dim=1).cumsum(dim=2)
    flat_table = table.flatten(start_dim=1)  # (B, (H+1) * (W+1))

    def lookup(r: Tensor, c: Tensor) -> Tensor:
        """S[b, r, c] for index tensors that broadcast to (B, m, H, W)."""
        index = (r * (W + 1) + c).expand(B, m, H, W).reshape(B, -1)
        return flat_table.gather(1, index).view(B, m, H, W)

    heights = sizes[:, :, 0].view(B, m, 1, 1)
    widths = sizes[:, :, 1].view(B, m, 1, 1)
    top = torch.arange(H, device=device).view(H, 1)  # anchor rows
    left = torch.arange(W, device=device).view(1, W)  # anchor columns
    bottom = top + heights  # one past the item's last row, (B, m, H, 1)
    right = left + widths  # one past the item's last column, (B, m, 1, W)

    in_bounds = (bottom <= H) & (right <= W)
    # Clamp so out-of-bounds anchors still index the table; in_bounds masks them.
    bottom = bottom.clamp(max=H)
    right = right.clamp(max=W)
    occupied_inside = (
        lookup(bottom, right)
        - lookup(top, right)
        - lookup(bottom, left)
        + lookup(top, left)
    )
    is_item = (heights > 0) & (widths > 0)
    return in_bounds & (occupied_inside == 0) & is_item


def place_items(
    grid: UInt8[Tensor, "N H W"],
    items: Int64[Tensor, "N k 2"],
    item_index: Int64[Tensor, " N"],
    row: Int64[Tensor, " N"],
    col: Int64[Tensor, " N"],
) -> tuple[
    UInt8[Tensor, "N H W"],
    Int64[Tensor, "N k-1 2"],
    Float32[Tensor, " N"],
]:
    """Place one item on each grid and return what is known afterwards.

    Row ``n`` places ``items[n, item_index[n]]`` with its top-left corner at
    ``(row[n], col[n])``. The placements are not checked and the inputs are not
    modified.

    Returns:
        The new grids, the other k - 1 items in their original order, and the
        placed area as a fraction of the bin.
    """
    N, H, W = grid.shape
    k = items.shape[1]
    device = grid.device

    # The chosen item of each row: items[n, item_index[n]].
    size = items[torch.arange(N, device=device), item_index]  # (N, 2)
    height, width = size[:, 0], size[:, 1]  # (N,) each

    # Mark the rectangle. A cell (r, c) is covered when
    # row <= r < row + height and col <= c < col + width.
    r = torch.arange(H, device=device).view(1, H, 1)
    c = torch.arange(W, device=device).view(1, 1, W)
    top, left = row.view(N, 1, 1), col.view(N, 1, 1)
    covered = (
        (r >= top)
        & (r < top + height.view(N, 1, 1))
        & (c >= left)
        & (c < left + width.view(N, 1, 1))
    )  # (N, H, W)
    new_grid = grid | covered.to(torch.uint8)  # a new tensor; grid is unchanged

    # Reward: the placed area as a fraction of the bin.
    reward = (height * width).to(torch.float32) / (H * W)

    # Kept items: output slot j reads input slot j if j < item_index, and
    # input slot j + 1 otherwise, which skips the chosen slot.
    slots = torch.arange(k - 1, device=device).view(1, k - 1)
    source = slots + (slots >= item_index.view(N, 1)).long()  # (N, k - 1)
    kept_items = items.gather(1, source.unsqueeze(-1).expand(N, k - 1, 2))

    return new_grid, kept_items, reward


def append_item(
    kept_items: Int64[Tensor, "N j 2"],
    arriving: Int64[Tensor, "N 2"],
) -> Int64[Tensor, "N j+1 2"]:
    """Put the arriving item in a new last slot of each window."""
    return torch.cat([kept_items, arriving.unsqueeze(1)], dim=1)


def unknown_item(count: int, device: torch.device) -> Int64[Tensor, "count 2"]:
    """Return ``count`` items that stand for "the arriving item is not known"."""
    return torch.zeros(count, 2, dtype=torch.int64, device=device)
