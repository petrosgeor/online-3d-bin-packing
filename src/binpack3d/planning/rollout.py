"""Inference-time planning: Monte Carlo truncated rollout over a value network."""

import torch
from jaxtyping import Bool, Float32, Int64
from torch import Tensor

from binpack3d.env.afterstates import candidate_afterstates
from binpack3d.env.candidates import landed_candidates, snap_to_lattice
from binpack3d.env.environment import Observation
from binpack3d.env.generators import ItemGenerator
from binpack3d.env.placement import append_item
from binpack3d.policies import Policy
from binpack3d.policy_iteration.acting import one_step_scores
from binpack3d.policy_iteration.value import ValueNetwork


def _select_root_pairs(
    network: ValueNetwork,
    obs: Observation,
    selection_window: int,
    bin_size: Float32[Tensor, " 3"],
    score_chunk: int,
    top_k: int | None,
) -> Int64[Tensor, "N 2"]:
    """Return the ``(bin, candidate)`` pairs to roll out from the root state."""
    if top_k is None:
        return obs.valid.nonzero()

    first_scores: Float32[Tensor, "B C"] = one_step_scores(
        network, obs, selection_window, bin_size, score_chunk
    )
    k_keep = min(top_k, obs.valid.shape[1])
    top_values: Float32[Tensor, "B k_keep"]
    top_indices: Int64[Tensor, "B k_keep"]
    top_values, top_indices = first_scores.topk(k_keep, dim=1)

    selected: Bool[Tensor, "B C"] = torch.zeros_like(obs.valid)
    selected.scatter_(1, top_indices, top_values.isfinite())
    return selected.nonzero()


def _sample_arrivals(
    item_generator: ItemGenerator,
    batch_size: int,
    num_samples: int,
    steps: int,
    tolerance: float,
    device: torch.device,
    rng: torch.Generator,
) -> Float32[Tensor, "B M S 3"]:
    """Draw ``num_samples`` future arrival sequences of length ``steps`` per bin.

    Drawn on CPU with ``rng`` and snapped to the coordinate lattice before
    moving to ``device``, matching ``BinPackingEnv._draw_sequence``.
    """
    raw: Float32[Tensor, "total 3"] = item_generator.sample(
        batch_size * num_samples * steps, rng
    )
    snapped: Float32[Tensor, "total 3"] = snap_to_lattice(raw, tolerance)
    return snapped.to(device).reshape(batch_size, num_samples, steps, 3)


def _score_leaves(
    network: ValueNetwork,
    boxes: Float32[Tensor, "N max_items 6"],
    count: Int64[Tensor, " N"],
    items: Float32[Tensor, "N k 3"],
    bin_size: Float32[Tensor, " 3"],
    score_chunk: int,
) -> Float32[Tensor, " N"]:
    """Evaluate ``network`` on ``N`` leaf afterstates, ``score_chunk`` at a time."""
    N = count.shape[0]
    if N == 0:
        return boxes.new_zeros(0)

    parts: list[Float32[Tensor, " chunk"]] = []
    for start in range(0, N, score_chunk):
        rows = slice(start, start + score_chunk)
        parts.append(network(boxes[rows], count[rows], items[rows], bin_size))
    return torch.cat(parts)


def rollout_scores(
    network: ValueNetwork,
    base_policy: Policy,
    obs: Observation,
    selection_window: int,
    bin_size: Float32[Tensor, " 3"],
    tolerance: float,
    item_generator: ItemGenerator,
    depth: int,
    num_samples: int,
    rng: torch.Generator,
    score_chunk: int,
    rollout_chunk: int = 256,
    top_k: int | None = None,
) -> Float32[Tensor, "B C"]:
    """Score candidates with Monte Carlo truncated rollout of depth ``H = depth``.

    For each searched candidate ``a`` at state ``s``:

        Q_H(s, a) = r_0 + (1 / M) * sum_{j=1}^M [
            sum_{tau=1}^{H} r_tau^(j) + V(x_H^(j))
        ]

    Candidate ``a`` is placed at step 0 via ``candidate_afterstates``. For each
    rollout step ``tau = 1 .. H``, an imagined arriving item is drawn from
    ``item_generator`` (shared across every candidate of the same bin as Common
    Random Numbers), appended to the lookahead window, and placed using
    ``base_policy``. A simulated trajectory that has no legal placement stops
    early with zero remaining return (no leaf value is added). Still-alive
    trajectories after step ``H`` receive ``network(leaf)``.

    When ``depth == 0``, returns ``one_step_scores`` directly (``base_policy``,
    ``num_samples``, ``rng`` and ``top_k`` are unused). When ``top_k`` is given
    for ``depth >= 1``, only the top ``top_k`` valid candidates per bin
    (ranked by one-step score) are rolled out; every other entry is ``-inf``.

    Runs without gradients. ``network`` and ``bin_size`` must be on the device
    of ``obs``. ``rng`` must be a CPU ``torch.Generator``.

    Raises:
        ValueError: if ``depth`` is negative, if any count, chunk size or
            tolerance is invalid, or if
            ``selection_window`` is not in ``1 .. k``.
    """
    k = obs.items.shape[1]
    if depth < 0:
        raise ValueError(f"depth must be at least 0, got {depth}")
    for name, value in (
        ("num_samples", num_samples),
        ("score_chunk", score_chunk),
        ("rollout_chunk", rollout_chunk),
    ):
        if value < 1:
            raise ValueError(f"{name} must be at least 1, got {value}")
    if top_k is not None and top_k < 1:
        raise ValueError(f"top_k must be at least 1, got {top_k}")
    if tolerance <= 0:
        raise ValueError(f"tolerance must be positive, got {tolerance}")
    if not 1 <= selection_window <= k:
        raise ValueError(
            f"selection_window must be in 1..lookahead ({k}), got {selection_window}"
        )

    if depth == 0:
        return one_step_scores(network, obs, selection_window, bin_size, score_chunk)

    device = obs.valid.device
    B = obs.boxes.shape[0]
    M = num_samples

    with torch.no_grad():
        # 1. Pick which (bin, candidate) pairs to roll out.
        pairs: Int64[Tensor, "N 2"] = _select_root_pairs(
            network, obs, selection_window, bin_size, score_chunk, top_k
        )
        scores: Float32[Tensor, "B C"] = torch.full(
            obs.valid.shape,
            fill_value=-torch.inf,
            dtype=torch.float32,
            device=device,
        )
        N = len(pairs)
        if N == 0:
            return scores

        bin_index: Int64[Tensor, " N"] = pairs[:, 0]
        candidate_index: Int64[Tensor, " N"] = pairs[:, 1]

        # 2. Draw M arrival sequences of length H per bin (Common Random Numbers).
        arrivals: Float32[Tensor, "B M S 3"] = _sample_arrivals(
            item_generator, B, M, depth, tolerance, device, rng
        )

        # 3. Simulate the N * M trajectories in outer chunks to bound GPU memory
        # inside landed_candidates.
        total = N * M
        trajectory_returns: Float32[Tensor, " total"] = torch.empty(
            total, dtype=torch.float32, device=device
        )

        for start in range(0, total, rollout_chunk):
            end = min(start + rollout_chunk, total)
            traj_idx: Int64[Tensor, " chunk"] = torch.arange(start, end, device=device)
            pair_idx: Int64[Tensor, " chunk"] = traj_idx // M
            active_sample: Int64[Tensor, " chunk"] = traj_idx % M
            active_bin: Int64[Tensor, " chunk"] = bin_index[pair_idx]
            chunk_candidate: Int64[Tensor, " chunk"] = candidate_index[pair_idx]

            # Step tau = 0: place the root candidate deterministically.
            active_boxes: Float32[Tensor, "A max_items 6"]
            active_count: Int64[Tensor, " A"]
            active_items: Float32[Tensor, "A k 3"]
            reward_0: Float32[Tensor, " chunk"]
            active_boxes, active_count, active_items, reward_0 = candidate_afterstates(
                obs, active_bin, chunk_candidate, selection_window, bin_size
            )
            chunk_return: Float32[Tensor, " chunk"] = reward_0.clone()
            alive_slots: Int64[Tensor, " A"] = torch.arange(end - start, device=device)

            # Steps tau = 1 .. H: reveal an imagined arrival and act with base_policy.
            for step in range(depth):
                if len(alive_slots) == 0:
                    break

                arriving: Float32[Tensor, "A 3"] = arrivals[
                    active_bin, active_sample, step
                ]
                sim_items: Float32[Tensor, "A k 3"] = append_item(
                    active_items[:, :-1, :], arriving
                )
                candidates: Float32[Tensor, "A C 6"]
                valid: Bool[Tensor, "A C"]
                candidates, valid = landed_candidates(
                    active_boxes,
                    active_count,
                    sim_items[:, :selection_window],
                    bin_size,
                    tolerance,
                )

                still_alive: Bool[Tensor, " A"] = valid.any(dim=1)
                alive_slots = alive_slots[still_alive]
                if len(alive_slots) == 0:
                    break

                active_boxes = active_boxes[still_alive]
                active_count = active_count[still_alive]
                sim_items = sim_items[still_alive]
                active_bin = active_bin[still_alive]
                active_sample = active_sample[still_alive]

                sim_obs = Observation(
                    boxes=active_boxes,
                    count=active_count,
                    items=sim_items,
                    candidates=candidates[still_alive],
                    valid=valid[still_alive],
                )
                actions: Int64[Tensor, " A"] = base_policy(sim_obs)
                every_active: Int64[Tensor, " A"] = torch.arange(
                    len(alive_slots), device=device
                )
                reward_step: Float32[Tensor, " A"]
                active_boxes, active_count, active_items, reward_step = (
                    candidate_afterstates(
                        sim_obs, every_active, actions, selection_window, bin_size
                    )
                )
                chunk_return[alive_slots] += reward_step

            # Leaf value for trajectories that stayed alive through step H.
            if len(alive_slots) > 0:
                leaf_values: Float32[Tensor, " A"] = _score_leaves(
                    network,
                    active_boxes,
                    active_count,
                    active_items,
                    bin_size,
                    score_chunk,
                )
                chunk_return[alive_slots] += leaf_values

            trajectory_returns[start:end] = chunk_return

        # 4. Average over the M scenarios and scatter into (B, C).
        pair_scores: Float32[Tensor, " N"] = trajectory_returns.reshape(N, M).mean(
            dim=1
        )
        scores[bin_index, candidate_index] = pair_scores

    return scores
