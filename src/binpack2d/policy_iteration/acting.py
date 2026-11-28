"""Choosing actions: score every candidate placement, then pick the best."""

import torch
from jaxtyping import Bool, Float32, Int64, UInt8
from torch import Tensor

from binpack2d.env.environment import Observation
from binpack2d.env.placement import append_item, place_items, unknown_item
from binpack2d.policy_iteration.value import ValueNetwork


def one_step_scores(
    network: ValueNetwork, obs: Observation
) -> Float32[Tensor, "B m H W"]:
    """Score every valid placement as reward + V(afterstate).

    The afterstate's last item slot is ``(0, 0)``, because the next item has not
    been revealed. Invalid placements score ``-inf``. Runs without gradients.
    """
    with torch.no_grad():
        # List the candidates: every true entry of obs.mask is one row
        # (bin, item, row, col).
        candidates: Int64[Tensor, "N 4"] = obs.mask.nonzero()
        bin_index: Int64[Tensor, " N"] = candidates[:, 0]
        item_index: Int64[Tensor, " N"] = candidates[:, 1]
        row: Int64[Tensor, " N"] = candidates[:, 2]
        col: Int64[Tensor, " N"] = candidates[:, 3]
        N = len(candidates)

        # Build the N afterstates. Candidate n starts from its own bin's
        # grid and items, so a bin with several candidates is repeated.
        grid: UInt8[Tensor, "N H W"] = obs.grid[bin_index]
        items: Int64[Tensor, "N k 2"] = obs.items[bin_index]
        grid_after: UInt8[Tensor, "N H W"]
        kept: Int64[Tensor, "N k-1 2"]
        reward: Float32[Tensor, " N"]
        grid_after, kept, reward = place_items(grid, items, item_index, row, col)

        # Fill the last slot: the arriving item is not known.
        unknown: Int64[Tensor, "N 2"] = unknown_item(N, kept.device)
        items_after: Int64[Tensor, "N k 2"] = append_item(kept, unknown)

        # Score the N afterstates with one call to the network.
        values: Float32[Tensor, " N"] = network.forward(grid_after, items_after)

        # Write reward + value at each candidate's position; every other
        # position keeps -inf.
        scores: Float32[Tensor, "B m H W"] = torch.full(
            obs.mask.shape, -torch.inf, dtype=torch.float32, device=values.device
        )
        scores[bin_index, item_index, row, col] = reward + values
    return scores


def greedy_actions(scores: Float32[Tensor, "B m H W"]) -> Int64[Tensor, "B 3"]:
    """Return each bin's highest-scoring placement as ``(item_index, row, col)``.

    Raises:
        ValueError: if a bin has no finite score.
    """
    H, W = scores.shape[2:]

    # Flatten each bin's scores to one row. Entry (i, r, c) lands at
    # position i * H * W + r * W + c.
    flat: Float32[Tensor, "B m*H*W"] = scores.flatten(start_dim=1)

    # Raise if any bin has no finite score.
    has_valid: Bool[Tensor, " B"] = flat.isfinite().any(dim=1)
    if not has_valid.all():
        bins = (~has_valid).nonzero().flatten().tolist()
        raise ValueError(f"bins {bins} have no valid placement")

    # Take the argmax per bin and invert the flattening formula above.
    best: Int64[Tensor, " B"] = flat.argmax(dim=1)
    item_index: Int64[Tensor, " B"] = best // (H * W)
    row: Int64[Tensor, " B"] = (best % (H * W)) // W
    col: Int64[Tensor, " B"] = best % W
    return torch.stack([item_index, row, col], dim=1)
