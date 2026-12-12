"""Greedy acting over all placements or one proposed placement per item."""

import torch
from jaxtyping import Bool, Float32, Int64
from torch import Tensor

from binpack3d.env.afterstates import candidate_afterstates
from binpack3d.env.environment import Observation
from binpack3d.env.indexing import candidate_count
from binpack3d.policies.placer import PlacerNetwork
from binpack3d.policy_iteration.value import ValueNetwork


def _score_pairs(
    network: ValueNetwork,
    obs: Observation,
    bin_index: Int64[Tensor, " N"],
    candidate_index: Int64[Tensor, " N"],
    selection_window: int,
    bin_size: Float32[Tensor, " 3"],
    chunk_size: int,
) -> Float32[Tensor, " N"]:
    """Score listed ``(bin, candidate)`` pairs as ``r + V(x)`` in chunks."""
    N = len(bin_index)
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
    return torch.cat(chunk_scores) if chunk_scores else obs.boxes.new_zeros(0)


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

        # 2. Score the pairs, chunk_size at a time: build their afterstates,
        # then run the network once on them.
        pair_scores: Float32[Tensor, " N"] = _score_pairs(
            network,
            obs,
            bin_index,
            candidate_index,
            selection_window,
            bin_size,
            chunk_size,
        )

        # 3. Write each pair's score into its bin's row; every other entry is
        # -inf.
        scores: Float32[Tensor, "B C"] = torch.full(
            obs.valid.shape,
            fill_value=-torch.inf,
            dtype=torch.float32,
            device=obs.valid.device,
        )
        scores[bin_index, candidate_index] = pair_scores

    return scores


def placer_item_candidates(
    placer: PlacerNetwork,
    obs: Observation,
    selection_window: int,
    bin_size: Float32[Tensor, " 3"],
    chunk_size: int,
) -> tuple[Int64[Tensor, " M"], Int64[Tensor, " M"], Int64[Tensor, " M"]]:
    """Pick one placement candidate per feasible ``(bin, item_slot)`` pair.

    Packs the valid candidates of all feasible ``(bin, item_slot)`` pairs into
    a compact CSR-style padded batch and scores them with ``placer`` in chunks
    of ``chunk_size``. Returns ``(item_bin, item_slot, flat_candidate_index)``
    of length ``M``. When ``M == 0``, returns three empty ``int64`` tensors on
    ``obs.valid.device``.

    Runs without gradients. ``placer`` and ``bin_size`` must be on the device
    of ``obs``.

    Raises:
        ValueError: if ``chunk_size < 1``, ``selection_window`` is not in
            ``1..k``, ``placer.lookahead != k``, or ``obs.valid.shape[1]`` does
            not equal ``candidate_count(selection_window, max_items)``.
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be at least 1, got {chunk_size}")
    k = obs.items.shape[1]
    if not 1 <= selection_window <= k:
        raise ValueError(
            f"selection_window must be in 1..lookahead ({k}), got {selection_window}"
        )
    if placer.lookahead != k:
        raise ValueError(
            f"placer has lookahead {placer.lookahead}, observation has {k}"
        )
    expected_c = candidate_count(selection_window, obs.boxes.shape[1])
    if obs.valid.shape[1] != expected_c:
        raise ValueError(
            f"candidate table width ({obs.valid.shape[1]}) does not match "
            f"expected {expected_c} for selection_window={selection_window} "
            f"and max_items={obs.boxes.shape[1]}"
        )

    B = obs.boxes.shape[0]
    m = selection_window
    c_item = expected_c // m
    device = obs.valid.device

    with torch.no_grad():
        slot_valid: Bool[Tensor, "B m c_item"] = obs.valid.reshape(B, m, c_item)
        slot_cands: Float32[Tensor, "B m c_item 6"] = obs.candidates.reshape(
            B, m, c_item, 6
        )

        item_feasible: Bool[Tensor, "B m"] = slot_valid.any(dim=2)
        feasible_pairs: Int64[Tensor, "M 2"] = item_feasible.nonzero()
        item_bin: Int64[Tensor, " M"] = feasible_pairs[:, 0]
        item_slot: Int64[Tensor, " M"] = feasible_pairs[:, 1]
        M = len(feasible_pairs)
        if M == 0:
            empty: Int64[Tensor, " M"] = torch.empty(
                0, dtype=torch.int64, device=device
            )
            return item_bin, item_slot, empty

        selected_valid: Bool[Tensor, "M c_item"] = slot_valid[item_bin, item_slot]
        cand_pairs: Int64[Tensor, "N_cand 2"] = selected_valid.nonzero()
        m_row: Int64[Tensor, " N_cand"] = cand_pairs[:, 0]
        local_idx: Int64[Tensor, " N_cand"] = cand_pairs[:, 1]
        lengths: Int64[Tensor, " M"] = selected_valid.sum(dim=1)
        max_cands = int(lengths.max())
        starts: Int64[Tensor, " M"] = lengths.cumsum(dim=0) - lengths

        pos: Int64[Tensor, " C_pack"] = torch.arange(max_cands, device=device)
        cand_valid: Bool[Tensor, "M C_pack"] = pos[None, :] < lengths[:, None]
        flat_pos: Int64[Tensor, "M C_pack"] = (
            starts[:, None] + pos[None, :]
        ).clamp_max(len(cand_pairs) - 1)
        cand_flat_idx: Int64[Tensor, "M C_pack"] = (
            item_slot[:, None] * c_item + local_idx[flat_pos]
        )
        valid_cands: Float32[Tensor, "N_cand 6"] = slot_cands[
            item_bin[m_row], item_slot[m_row], local_idx
        ]
        cand_boxes: Float32[Tensor, "M C_pack 6"] = torch.where(
            cand_valid[:, :, None],
            valid_cands[flat_pos],
            0.0,
        )

        picked_chunks: list[Int64[Tensor, " chunk"]] = []
        for start in range(0, M, chunk_size):
            rows = slice(start, start + chunk_size)
            chunk_bins = item_bin[rows]
            logits = placer(
                obs.boxes[chunk_bins],
                obs.count[chunk_bins],
                obs.items[chunk_bins],
                item_slot[rows],
                cand_boxes[rows],
                cand_valid[rows],
                bin_size,
            )
            best_packed = logits.argmax(dim=-1)
            picked_chunks.append(
                cand_flat_idx[rows].gather(1, best_packed[:, None]).squeeze(1)
            )
        return item_bin, item_slot, torch.cat(picked_chunks)


@torch.no_grad()
def one_step_item_scores(
    network: ValueNetwork,
    placer: PlacerNetwork,
    obs: Observation,
    selection_window: int,
    bin_size: Float32[Tensor, " 3"],
    chunk_size: int,
) -> tuple[Float32[Tensor, "B m"], Int64[Tensor, "B m"]]:
    """Score each item at the placement proposed by the placer.

    Return (item_scores, item_candidates). For feasible slot i in bin b,
    item_candidates[b, i] is the flat action index for env.step and
    item_scores[b, i] is r + V(x) for that exact placement.
    Infeasible slots have score -inf and candidate index -1.
    """
    B = obs.boxes.shape[0]
    m = selection_window
    device = obs.valid.device

    # 1. Propose one placement per feasible (bin, item) pair.
    item_bin: Int64[Tensor, " M"]
    item_slot: Int64[Tensor, " M"]
    proposed: Int64[Tensor, " M"]
    item_bin, item_slot, proposed = placer_item_candidates(
        placer, obs, m, bin_size, chunk_size
    )

    # 2. Evaluate only those placements.
    scores: Float32[Tensor, " M"] = _score_pairs(
        network, obs, item_bin, proposed, m, bin_size, chunk_size
    )

    # 3. Restore the window layout, keeping each score with its proposal.
    item_scores: Float32[Tensor, "B m"] = torch.full(
        (B, m), -torch.inf, dtype=torch.float32, device=device
    )
    item_candidates: Int64[Tensor, "B m"] = torch.full(
        (B, m), -1, dtype=torch.int64, device=device
    )
    item_scores[item_bin, item_slot] = scores
    item_candidates[item_bin, item_slot] = proposed
    return item_scores, item_candidates


def _refine_placements(
    network: ValueNetwork,
    obs: Observation,
    chosen_item: Int64[Tensor, " B"],
    selection_window: int,
    bin_size: Float32[Tensor, " 3"],
    chunk_size: int,
) -> Int64[Tensor, " B"]:
    """Return the best flat action after scoring all placements of each chosen item."""
    B, C = obs.valid.shape
    c_item = C // selection_window
    device = obs.valid.device

    # Each item's placements occupy a contiguous block in the candidate table.
    slot_valid: Bool[Tensor, "B m c_item"] = obs.valid.reshape(
        B, selection_window, c_item
    )
    chosen_valid = slot_valid[torch.arange(B, device=device), chosen_item]
    bin_index, local_index = chosen_valid.nonzero(as_tuple=True)
    offset: Int64[Tensor, " B"] = chosen_item * c_item
    candidate_index: Int64[Tensor, " N"] = offset[bin_index] + local_index

    scores: Float32[Tensor, "B c_item"] = torch.full(
        (B, c_item), -torch.inf, dtype=torch.float32, device=device
    )
    scores[bin_index, local_index] = _score_pairs(
        network, obs, bin_index, candidate_index, selection_window, bin_size, chunk_size
    )
    return offset + scores.argmax(dim=1)


@torch.no_grad()
def sequential_actions(
    network: ValueNetwork,
    placer: PlacerNetwork,
    obs: Observation,
    selection_window: int,
    bin_size: Float32[Tensor, " 3"],
    chunk_size: int,
) -> Int64[Tensor, " B"]:
    """Select an item using the placer's proposals, then refine its placement.

    Return one flat candidate index per bin. Raise ValueError if any bin
    has no feasible item.
    """
    # Stage 1. Compare one proposed placement per item.
    item_scores, _ = one_step_item_scores(
        network, placer, obs, selection_window, bin_size, chunk_size
    )
    has_valid: Bool[Tensor, " B"] = item_scores.isfinite().any(dim=1)
    if not has_valid.all():
        bins = (~has_valid).nonzero().flatten().tolist()
        raise ValueError(f"bins {bins} have no valid candidate")
    chosen_item: Int64[Tensor, " B"] = item_scores.argmax(dim=1)

    # Stage 2. Optimize placement with the item fixed.
    return _refine_placements(
        network, obs, chosen_item, selection_window, bin_size, chunk_size
    )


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
