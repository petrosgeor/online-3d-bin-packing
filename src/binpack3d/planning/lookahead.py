"""Certainty-equivalent box-order search followed by optional policy rollout."""

import torch
from jaxtyping import Bool, Float32, Int64
from torch import Tensor

from binpack3d.env.afterstates import candidate_afterstates
from binpack3d.env.candidates import landed_candidates
from binpack3d.env.environment import Observation
from binpack3d.env.indexing import candidate_count
from binpack3d.env.placement import append_item
from binpack3d.planning.rollout import rollout_values
from binpack3d.policies import Policy
from binpack3d.policies.placer import PlacerNetwork
from binpack3d.policy_iteration.acting import placer_item_candidates
from binpack3d.policy_iteration.value import ValueNetwork


def box_lookahead_scores(
    network: ValueNetwork,
    placer: PlacerNetwork,
    obs: Observation,
    selection_window: int,
    bin_size: Float32[Tensor, " 3"],
    tolerance: float,
    mean_item: Float32[Tensor, " 3"],
    depth: int,
    score_chunk: int,
    search_chunk: int = 32,
    base_policy: Policy | None = None,
    rollout_horizon: int = 0,
) -> tuple[Float32[Tensor, "B m"], Int64[Tensor, "B m"]]:
    """Search ``depth`` box choices and roll out ``base_policy`` for ``rollout_horizon`` steps.

    For each feasible root box slot ``u_0^1`` in ``0 .. m - 1``, evaluates:

        Q_{l,H}(s_0, u_0^1) = max_{u_1^1, ..., u_{l-1}^1} [
            sum_{tau=0}^{l-1} r(s_tau, u_tau^1, mu_phi^2(s_tau, u_tau^1))
            + V_H^mu(x_{l-1})
        ]

    The placer fixes each searched placement. From each leaf, V_H^mu adds
    H policy rewards and the value of the last afterstate before maximizing
    over branches. At H=0 it reduces to V_theta and needs no policy.
    Both phases reveal the same mean item at each step. A branch with no
    legal action keeps its accumulated reward and receives no leaf value.

    Returns ``(scores, root_candidates)`` of shape ``(B, m)``. Infeasible root
    slots have score ``-inf`` and candidate ``-1``.

    Runs without gradients. ``network``, ``placer``, ``bin_size`` and
    ``mean_item`` must be on the device of ``obs``.

    Raises:
        ValueError: if any parameter is out of range, model shapes mismatch
            ``obs`` or ``selection_window``, or any bin has no valid candidate.
    """
    if depth < 1:
        raise ValueError(f"depth must be at least 1, got {depth}")
    if rollout_horizon < 0:
        raise ValueError("rollout_horizon must be nonnegative")
    if rollout_horizon > 0 and base_policy is None:
        raise ValueError("a positive rollout horizon requires a base policy")
    for name, value in (
        ("score_chunk", score_chunk),
        ("search_chunk", search_chunk),
    ):
        if value < 1:
            raise ValueError(f"{name} must be at least 1, got {value}")
    if tolerance <= 0:
        raise ValueError(f"tolerance must be positive, got {tolerance}")

    k = obs.items.shape[1]
    if not 1 <= selection_window <= k:
        raise ValueError(
            f"selection_window must be in 1..lookahead ({k}), got {selection_window}"
        )
    if placer.lookahead != k:
        raise ValueError(
            f"placer has lookahead {placer.lookahead}, observation has {k}"
        )
    if network.lookahead != k:
        raise ValueError(
            f"network has lookahead {network.lookahead}, observation has {k}"
        )
    if network.selection_window != selection_window:
        raise ValueError(
            f"network has selection_window {network.selection_window}, "
            f"expected {selection_window}"
        )
    expected_c = candidate_count(selection_window, obs.boxes.shape[1])
    if obs.valid.shape[1] != expected_c:
        raise ValueError(
            f"candidate table width ({obs.valid.shape[1]}) does not match "
            f"expected {expected_c} for selection_window={selection_window} "
            f"and max_items={obs.boxes.shape[1]}"
        )
    has_valid: Bool[Tensor, " B"] = obs.valid.any(dim=1)
    if not has_valid.all():
        bins = (~has_valid).nonzero().flatten().tolist()
        raise ValueError(f"bins {bins} have no valid candidate")

    B = obs.boxes.shape[0]
    m = selection_window
    device = obs.valid.device

    mean_arriving = mean_item.to(device=device)

    def continuation(
        boxes: Float32[Tensor, "N max_items 6"],
        count: Int64[Tensor, " N"],
        items: Float32[Tensor, "N k 3"],
    ) -> Float32[Tensor, " N"]:
        # One expansion can produce m times as many leaves as parent states.
        # Only positive horizons need to rebuild candidate tables at the leaves.
        chunk_size = search_chunk if rollout_horizon else score_chunk
        arrivals = mean_arriving.expand(len(count), rollout_horizon, 3)
        values = boxes.new_empty(len(count))
        for start in range(0, len(count), chunk_size):
            rows = slice(start, start + chunk_size)
            values[rows] = rollout_values(
                network,
                base_policy,
                boxes[rows],
                count[rows],
                items[rows],
                arrivals[rows],
                m,
                bin_size,
                tolerance,
                score_chunk,
            )
        return values

    with torch.no_grad():
        best_root_scores: Float32[Tensor, "B m"] = torch.full(
            (B, m), fill_value=-torch.inf, dtype=torch.float32, device=device
        )
        root_candidates: Int64[Tensor, "B m"] = torch.full(
            (B, m), fill_value=-1, dtype=torch.int64, device=device
        )

        # Depth 0: pick one placement per feasible (bin, item_slot) via placer.
        item_bin: Int64[Tensor, " M"]
        item_slot: Int64[Tensor, " M"]
        root_cand: Int64[Tensor, " M"]
        item_bin, item_slot, root_cand = placer_item_candidates(
            placer, obs, selection_window, bin_size, score_chunk
        )
        M = len(item_bin)
        if M == 0:
            return best_root_scores, root_candidates

        root_candidates[item_bin, item_slot] = root_cand

        f_boxes: Float32[Tensor, "M max_items 6"]
        f_count: Int64[Tensor, " M"]
        f_items: Float32[Tensor, "M k 3"]
        f_cum: Float32[Tensor, " M"]
        f_boxes, f_count, f_items, f_cum = candidate_afterstates(
            obs, item_bin, root_cand, selection_window, bin_size
        )

        if depth == 1:
            best_root_scores[item_bin, item_slot] = f_cum + continuation(
                f_boxes, f_count, f_items
            )
            return best_root_scores, root_candidates

        f_root_bin: Int64[Tensor, " M"] = item_bin
        f_root_slot: Int64[Tensor, " M"] = item_slot

        # Depths tau = 1 .. depth - 1: expand the frontier in chunks of search_chunk.
        for tau in range(1, depth):
            frontier_size = len(f_count)
            if frontier_size == 0:
                break

            is_final_depth = tau == depth - 1
            next_boxes: list[Float32[Tensor, "C_n max_items 6"]] = []
            next_count: list[Int64[Tensor, " C_n"]] = []
            next_items: list[Float32[Tensor, "C_n k 3"]] = []
            next_cum: list[Float32[Tensor, " C_n"]] = []
            next_root_bin: list[Int64[Tensor, " C_n"]] = []
            next_root_slot: list[Int64[Tensor, " C_n"]] = []

            for start in range(0, frontier_size, search_chunk):
                rows = slice(start, start + search_chunk)
                c_boxes: Float32[Tensor, "chunk max_items 6"] = f_boxes[rows]
                c_count: Int64[Tensor, " chunk"] = f_count[rows]
                c_items: Float32[Tensor, "chunk k 3"] = f_items[rows]
                c_cum: Float32[Tensor, " chunk"] = f_cum[rows]
                c_root_bin: Int64[Tensor, " chunk"] = f_root_bin[rows]
                c_root_slot: Int64[Tensor, " chunk"] = f_root_slot[rows]
                chunk_n = len(c_count)

                sim_items: Float32[Tensor, "chunk k 3"] = append_item(
                    c_items[:, :-1, :], mean_arriving.expand(chunk_n, 3)
                )
                candidates: Float32[Tensor, "chunk C 6"]
                valid: Bool[Tensor, "chunk C"]
                candidates, valid = landed_candidates(
                    c_boxes, c_count, sim_items[:, :m], bin_size, tolerance
                )

                alive: Bool[Tensor, " chunk"] = valid.any(dim=1)
                dead: Bool[Tensor, " chunk"] = ~alive
                if dead.any():
                    dead_idx: Int64[Tensor, " dead_n"] = (
                        c_root_bin[dead] * m + c_root_slot[dead]
                    )
                    best_root_scores.view(-1).scatter_reduce_(
                        0, dead_idx, c_cum[dead], reduce="amax", include_self=True
                    )

                if not alive.any():
                    continue

                alive_bins: Int64[Tensor, " A"] = c_root_bin[alive]
                alive_roots: Int64[Tensor, " A"] = c_root_slot[alive]
                alive_cum: Float32[Tensor, " A"] = c_cum[alive]
                sim_obs = Observation(
                    boxes=c_boxes[alive],
                    count=c_count[alive],
                    items=sim_items[alive],
                    candidates=candidates[alive],
                    valid=valid[alive],
                )

                child_local: Int64[Tensor, " children"]
                child_cand: Int64[Tensor, " children"]
                child_local, _, child_cand = placer_item_candidates(
                    placer, sim_obs, selection_window, bin_size, score_chunk
                )
                child_boxes: Float32[Tensor, "children max_items 6"]
                child_count: Int64[Tensor, " children"]
                child_items: Float32[Tensor, "children k 3"]
                r_tau: Float32[Tensor, " children"]
                child_boxes, child_count, child_items, r_tau = candidate_afterstates(
                    sim_obs, child_local, child_cand, selection_window, bin_size
                )
                child_cum: Float32[Tensor, " children"] = alive_cum[child_local] + r_tau
                child_root_bin: Int64[Tensor, " children"] = alive_bins[child_local]
                child_root_slot: Int64[Tensor, " children"] = alive_roots[child_local]

                if is_final_depth:
                    leaf_total = child_cum + continuation(
                        child_boxes, child_count, child_items
                    )
                    leaf_root_idx: Int64[Tensor, " children"] = (
                        child_root_bin * m + child_root_slot
                    )
                    best_root_scores.view(-1).scatter_reduce_(
                        0,
                        leaf_root_idx,
                        leaf_total,
                        reduce="amax",
                        include_self=True,
                    )
                else:
                    next_boxes.append(child_boxes)
                    next_count.append(child_count)
                    next_items.append(child_items)
                    next_cum.append(child_cum)
                    next_root_bin.append(child_root_bin)
                    next_root_slot.append(child_root_slot)

            if not is_final_depth:
                if not next_boxes:
                    break
                f_boxes = torch.cat(next_boxes)
                f_count = torch.cat(next_count)
                f_items = torch.cat(next_items)
                f_cum = torch.cat(next_cum)
                f_root_bin = torch.cat(next_root_bin)
                f_root_slot = torch.cat(next_root_slot)

    return best_root_scores, root_candidates


def box_lookahead_actions(
    network: ValueNetwork,
    placer: PlacerNetwork,
    obs: Observation,
    selection_window: int,
    bin_size: Float32[Tensor, " 3"],
    tolerance: float,
    mean_item: Float32[Tensor, " 3"],
    depth: int,
    score_chunk: int,
    search_chunk: int = 32,
    base_policy: Policy | None = None,
    rollout_horizon: int = 0,
) -> Int64[Tensor, " B"]:
    """Choose each bin's best candidate via certainty-equivalent box lookahead.

    Runs ``box_lookahead_scores`` and returns the root flat candidate index
    corresponding to the highest-scoring window item slot per bin.

    Raises:
        ValueError: if any bin has no finite lookahead score, or on invalid inputs.
    """
    scores: Float32[Tensor, "B m"]
    root_candidates: Int64[Tensor, "B m"]
    scores, root_candidates = box_lookahead_scores(
        network=network,
        placer=placer,
        obs=obs,
        selection_window=selection_window,
        bin_size=bin_size,
        tolerance=tolerance,
        mean_item=mean_item,
        depth=depth,
        score_chunk=score_chunk,
        search_chunk=search_chunk,
        base_policy=base_policy,
        rollout_horizon=rollout_horizon,
    )
    has_finite: Bool[Tensor, " B"] = scores.isfinite().any(dim=1)
    if not has_finite.all():
        bins = (~has_finite).nonzero().flatten().tolist()
        raise ValueError(f"bins {bins} have no finite lookahead score")

    best_slot: Int64[Tensor, " B"] = scores.argmax(dim=1)
    every_bin: Int64[Tensor, " B"] = torch.arange(
        obs.boxes.shape[0], device=obs.valid.device
    )
    return root_candidates[every_bin, best_slot]
