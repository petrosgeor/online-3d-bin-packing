"""Choosing actions: score every valid candidate, then pick the best."""

import torch
from jaxtyping import Bool, Float32, Int64
from torch import Tensor

from binpack3d.env.afterstates import candidate_afterstates
from binpack3d.env.environment import Observation
from binpack3d.policy_iteration.value import ValueNetwork


def one_step_scores(
    network: ValueNetwork,
    obs: Observation,
    selection_window: int,
    bin_size: Float32[Tensor, " 3"],
    chunk_size: int,
) -> Float32[Tensor, "B C"]:
    """Score every valid candidate as reward + V(afterstate).

    ``scores[b, c]`` is ``r + V(x)`` for the afterstate ``x`` and reward ``r``
    of candidate ``c`` in bin ``b``, and ``-inf`` when the candidate is not
    valid. The afterstate's last item slot is the unknown item: the next item
    has not arrived.

    The valid candidates of all bins are scored together, ``chunk_size`` at a
    time: attention memory grows with the number of afterstates in one call.
    Runs without gradients. ``network`` must be on the device of ``obs``.

    Raises:
        ValueError: if ``chunk_size`` is less than 1.
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be at least 1, got {chunk_size}")

    with torch.no_grad():
        # 1. List the pairs: one (bin, candidate) row per valid candidate.
        pairs: Int64[Tensor, "N 2"] = obs.valid.nonzero()
        bin_index: Int64[Tensor, " N"] = pairs[:, 0]
        candidate_index: Int64[Tensor, " N"] = pairs[:, 1]
        N = len(pairs)

        # 2. Score the pairs, chunk_size at a time: build their afterstates,
        # then run the network once on them.
        chunk_scores: list[Float32[Tensor, " chunk"]] = []
        for start in range(0, N, chunk_size):
            # The pairs of this chunk: rows start .. start + chunk_size - 1
            # (fewer in the last chunk).
            rows = slice(start, start + chunk_size)
            chunk_bin_index: Int64[Tensor, " chunk"] = bin_index[rows]
            chunk_candidate_index: Int64[Tensor, " chunk"] = candidate_index[rows]

            boxes_after: Float32[Tensor, "chunk max_items 6"]
            count_after: Int64[Tensor, " chunk"]
            items_after: Float32[Tensor, "chunk k 3"]
            reward: Float32[Tensor, " chunk"]
            boxes_after, count_after, items_after, reward = candidate_afterstates(
                obs, chunk_bin_index, chunk_candidate_index, selection_window, bin_size
            )
            value: Float32[Tensor, " chunk"] = network(
                boxes_after, count_after, items_after, bin_size
            )
            chunk_scores.append(reward + value)
        pair_scores: Float32[Tensor, " N"] = (
            torch.cat(chunk_scores) if chunk_scores else obs.boxes.new_zeros(0)
        )

        # 3. Write each pair's score into its bin's row; every other entry is
        # -inf.
        scores: Float32[Tensor, "B C"]
        scores = torch.full(
            obs.valid.shape,
            fill_value=-torch.inf,
            dtype=torch.float32,
            device=obs.valid.device,
        )
        scores[bin_index, candidate_index] = pair_scores

    return scores


def greedy_actions(scores: Float32[Tensor, "B C"]) -> Int64[Tensor, " B"]:
    """Return each bin's highest-scoring candidate index.

    Among equal scores the lowest index wins. The index is the flat candidate
    index that ``env.step`` takes.

    Raises:
        ValueError: if a bin has no finite score.
    """
    has_valid: Bool[Tensor, " B"] = scores.isfinite().any(dim=1)
    if not has_valid.all():
        bins = (~has_valid).nonzero().flatten().tolist()
        raise ValueError(f"bins {bins} have no valid candidate")
    return scores.argmax(dim=1)
