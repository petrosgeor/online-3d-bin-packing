"""Choosing actions: score every candidate placement, then pick the best."""

import torch
from jaxtyping import Bool, Float32, Int64, UInt8
from torch import Tensor

from binpack2d.env.environment import Observation
from binpack2d.env.placement import append_item, place_items, unknown_item
from binpack2d.policy_iteration.value import ValueNetwork


def one_step_scores(
    network: ValueNetwork, obs: Observation, chunk_size: int
) -> Float32[Tensor, "B m H W"]:
    """Score every valid placement as reward + V(afterstate).

    The afterstate's last item slot is ``(0, 0)``, because the next item has not
    been revealed. Invalid placements score ``-inf``.

    The valid placements of all bins are scored together, ``chunk_size`` at a
    time: the network's activations grow with the number of afterstates in one
    call. Runs without gradients.

    Raises:
        ValueError: if ``chunk_size`` is less than 1.
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be at least 1, got {chunk_size}")

    with torch.no_grad():
        # List the candidates: every true entry of obs.mask is one row
        # (bin, item, row, col).
        candidates: Int64[Tensor, "N 4"] = obs.mask.nonzero()
        N = len(candidates)

        # Score the candidates chunk_size at a time: build their afterstates,
        # then run the network once on them.
        chunk_scores: list[Float32[Tensor, " chunk"]] = []
        for start in range(0, N, chunk_size):
            # The candidates of this chunk: rows start .. start + chunk_size - 1
            # (fewer in the last chunk).
            chunk: Int64[Tensor, "chunk 4"] = candidates[start : start + chunk_size]
            bin_index: Int64[Tensor, " chunk"] = chunk[:, 0]
            item_index: Int64[Tensor, " chunk"] = chunk[:, 1]
            row: Int64[Tensor, " chunk"] = chunk[:, 2]
            col: Int64[Tensor, " chunk"] = chunk[:, 3]

            # Build the afterstates. A candidate starts from its own bin's
            # grid and items, so a bin with several candidates is repeated.
            grid: UInt8[Tensor, "chunk H W"] = obs.grid[bin_index]
            items: Int64[Tensor, "chunk k 2"] = obs.items[bin_index]
            grid_after: UInt8[Tensor, "chunk H W"]
            kept: Int64[Tensor, "chunk k-1 2"]
            reward: Float32[Tensor, " chunk"]
            grid_after, kept, reward = place_items(grid, items, item_index, row, col)

            # Fill the last slot: the arriving item is not known.
            unknown: Int64[Tensor, "chunk 2"] = unknown_item(len(chunk), kept.device)
            items_after: Int64[Tensor, "chunk k 2"] = append_item(kept, unknown)

            # Score the chunk's afterstates with one call to the network.
            values: Float32[Tensor, " chunk"] = network.forward(grid_after, items_after)
            chunk_scores.append(reward + values)

        # Write reward + value at each candidate's position; every other
        # position keeps -inf.
        scores: Float32[Tensor, "B m H W"] = torch.full(
            obs.mask.shape, -torch.inf, dtype=torch.float32, device=obs.mask.device
        )
        if N > 0:
            scores[
                candidates[:, 0], candidates[:, 1], candidates[:, 2], candidates[:, 3]
            ] = torch.cat(chunk_scores)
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
