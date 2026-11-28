"""Placing: what adding one landed box does to a box list and its visible items."""

import torch
from jaxtyping import Float32, Int64
from torch import Tensor


def place_boxes(
    boxes: Float32[Tensor, "N max_items 6"],
    # number of placed boxes so also index of the placed item
    count: Int64[Tensor, " N"],
    items: Float32[Tensor, "N k 3"],
    item_index: Int64[Tensor, " N"],
    landed: Float32[Tensor, "N 6"],  # An already landed box which is going to be placed
    bin_size: Float32[Tensor, " 3"],
) -> tuple[
    Float32[Tensor, "N max_items 6"],
    Int64[Tensor, " N"],
    Float32[Tensor, "N k-1 3"],
    Float32[Tensor, " N"],
]:
    """Add one landed box to each box list and return what is known afterwards.

    Row ``n`` writes ``landed[n]`` into the first free row of ``boxes[n]`` and
    removes ``items[n, item_index[n]]`` from the visible items. ``landed[n]`` is
    the row of that placement in the candidate table. The placement is not
    checked against the validity mask, and the inputs are not modified. A full
    box list raises ``ValueError``.

    Returns:
        The new box lists, the new counts, the other k - 1 items in their
        original order, and the volume of the placed box as a fraction of the
        bin volume.
    """
    N, max_items, _ = boxes.shape
    k = items.shape[1]
    device = boxes.device

    full = count >= max_items
    if full.any():
        raise ValueError(
            f"box list is full ({max_items} boxes) in rows {full.nonzero().flatten().tolist()}"
        )

    # The new box goes into row count[n], the first free row.
    rows = torch.arange(N, device=device)
    new_boxes = boxes.clone()
    new_boxes[rows, count] = landed
    new_count = count + 1

    # Reward: the volume of the placed box as a fraction of the bin volume.
    sides = landed[:, 3:] - landed[:, :3]  # (N, 3)
    reward = sides.prod(dim=1) / bin_size.prod()

    # Kept items: output slot j reads input slot j if j < item_index, and
    # input slot j + 1 otherwise, which skips the chosen slot.
    slots = torch.arange(k - 1, device=device).view(1, k - 1)
    source = slots + (slots >= item_index.view(N, 1)).long()  # (N, k - 1)
    kept_items = items.gather(1, source.unsqueeze(-1).expand(N, k - 1, 3))

    return new_boxes, new_count, kept_items, reward


def append_item(
    kept_items: Float32[Tensor, "N j 3"],
    arriving: Float32[Tensor, "N 3"],
) -> Float32[Tensor, "N j+1 3"]:
    """Put the arriving item in a new last slot of each window."""
    return torch.cat([kept_items, arriving.unsqueeze(1)], dim=1)


def unknown_item(num_rows: int, device: torch.device) -> Float32[Tensor, "num_rows 3"]:
    """Return ``num_rows`` items that stand for "the arriving item is not known".

    Each one is a zero row, the same row that means "no item" in a window. In an
    afterstate the last slot always holds it: the item that arrives next is not
    revealed yet, whether or not the sequence has one left.
    """
    return torch.zeros(num_rows, 3, dtype=torch.float32, device=device)
