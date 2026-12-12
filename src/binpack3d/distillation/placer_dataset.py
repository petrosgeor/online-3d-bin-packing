"""Placement scores for distilling the greedy policy into the placer.

At every visited state ``s``, the collector records every legal candidate
``a`` and its one-step score

    Q_1(s, a) = r(s, a) + V(x(s, a)),

the quantity the greedy policy maximizes. The environment moves on with an
epsilon-greedy action, so states off the greedy path are visited too; the
recorded scores are the same whatever action is taken.
"""

from dataclasses import dataclass, fields
from pathlib import Path

import torch
from jaxtyping import Bool, Float32, Int64
from torch import Tensor

from binpack3d.env.environment import BinPackingEnv, Observation
from binpack3d.env.indexing import candidate_parts_from_index
from binpack3d.policies.random import random_actions
from binpack3d.policy_iteration.acting import greedy_actions, one_step_scores
from binpack3d.policy_iteration.value import ValueNetwork


@dataclass(frozen=True)
class PlacerDataset:
    """``N`` states and the legal candidates of each, packed one after another.

    The candidates of state ``i`` are rows ``offsets[i] .. offsets[i + 1] - 1``
    of the three ``valid_*`` tensors, in the order of their flat candidate
    index. Every state has at least one legal candidate.
    """

    boxes: Float32[Tensor, "N max_items 6"]
    """The placed boxes of each state, as in ``Observation.boxes``."""
    count: Int64[Tensor, " N"]
    """The number of placed boxes of each state."""
    items: Float32[Tensor, "N k 3"]
    """The k visible items of each state."""
    valid_candidates: Float32[Tensor, "total_valid 6"]
    """The landed box of each legal candidate."""
    valid_item_index: Int64[Tensor, " total_valid"]
    """The window slot (``0 .. m - 1``) of the item each legal candidate places."""
    valid_scores: Float32[Tensor, " total_valid"]
    """``Q_1(s, a) = r + V(x)`` of each legal candidate."""
    offsets: Int64[Tensor, " N+1"]
    """Where each state's candidates start; ``offsets[N]`` is ``total_valid``."""

    @property
    def num_states(self) -> int:
        """The number of states ``N``."""
        return int(self.count.shape[0])

    def save(self, path: Path) -> None:
        """Write the seven tensors to ``path`` as a plain dict."""
        torch.save(
            {field.name: getattr(self, field.name) for field in fields(self)}, path
        )

    @classmethod
    def load(cls, path: Path) -> "PlacerDataset":
        """Read a dataset that ``save`` wrote, onto the CPU."""
        tensors = torch.load(path, map_location="cpu", weights_only=True)
        return cls(**tensors)


@dataclass(frozen=True)
class CollectionStats:
    """The episodes that ended during one collection."""

    episodes_finished: int
    """Number of episodes that ended."""
    full_list_episodes: int
    """How many of them ended because the box list was full."""
    mean_finished_fill: float | None
    """Mean final fill of the episodes that ended; None if none ended."""


def epsilon_greedy_actions(
    obs: Observation,
    scores: Float32[Tensor, "B C"],
    epsilon: float,
    rng: torch.Generator,
) -> Int64[Tensor, " B"]:
    """Each bin takes a uniformly random valid candidate with probability ``epsilon``.

    Otherwise it takes its greedy candidate, ``greedy_actions(scores)``. The
    draws run on the CPU with ``rng``: first B uniform numbers that decide
    which bins explore, then one ``random_actions`` draw for every bin. With
    ``epsilon == 0`` nothing is drawn.

    Raises:
        ValueError: if ``epsilon`` is not in ``0 .. 1``.
    """
    if not 0.0 <= epsilon <= 1.0:
        raise ValueError(f"epsilon must be in 0..1, got {epsilon}")
    greedy: Int64[Tensor, " B"] = greedy_actions(scores)
    if epsilon == 0.0:
        return greedy

    B = scores.shape[0]
    explore: Bool[Tensor, " B"] = torch.rand(B, generator=rng) < epsilon
    random_choice: Int64[Tensor, " B"] = random_actions(obs, rng)
    return torch.where(explore.to(scores.device), random_choice, greedy)


def collect_placer_dataset(
    network: ValueNetwork,
    env: BinPackingEnv,
    steps_per_bin: int,
    epsilon: float,
    score_chunk: int,
    rng: torch.Generator,
    storage_device: torch.device | str = "cpu",
) -> tuple[PlacerDataset, CollectionStats]:
    """Play ``steps_per_bin`` epsilon-greedy steps in every bin and record each state.

    The environment is reset first, and a bin whose episode ends restarts at
    once, so the dataset holds ``steps_per_bin * B`` states, ordered by step
    and then by bin. A state's scores come from ``one_step_scores`` and do not
    depend on the action taken. Runs without gradients; the dataset is kept on
    ``storage_device``.

    Raises:
        ValueError: if ``steps_per_bin`` or ``score_chunk`` is less than 1,
            if ``epsilon`` is not in ``0 .. 1``, or if ``network`` and
            ``env`` differ in lookahead, selection window or device.
    """
    for name, value in (("steps_per_bin", steps_per_bin), ("score_chunk", score_chunk)):
        if value < 1:
            raise ValueError(f"{name} must be at least 1, got {value}")
    if not 0.0 <= epsilon <= 1.0:
        raise ValueError(f"epsilon must be in 0..1, got {epsilon}")
    if (network.lookahead, network.selection_window) != (
        env.lookahead,
        env.selection_window,
    ):
        raise ValueError(
            f"network has lookahead {network.lookahead} and selection window "
            f"{network.selection_window}, env has {env.lookahead} and "
            f"{env.selection_window}"
        )
    network_device = next(network.parameters()).device
    env_device = torch.empty(0, device=env.device).device  # "cuda" -> "cuda:0"
    if network_device != env_device:
        raise ValueError(f"network is on {network_device}, env is on {env_device}")

    m, max_items = env.selection_window, env.max_items
    boxes_parts: list[Float32[Tensor, "B max_items 6"]] = []
    count_parts: list[Int64[Tensor, " B"]] = []
    items_parts: list[Float32[Tensor, "B k 3"]] = []
    candidate_parts: list[Float32[Tensor, "n 6"]] = []
    item_index_parts: list[Int64[Tensor, " n"]] = []
    score_parts: list[Float32[Tensor, " n"]] = []
    valid_count_parts: list[Int64[Tensor, " B"]] = []
    finished_fill: list[Float32[Tensor, " d"]] = []
    finished_full: list[Bool[Tensor, " d"]] = []

    obs = env.reset()
    with torch.no_grad():
        for _ in range(steps_per_bin):
            # 1. Score every legal candidate of every bin: Q_1(s, a) = r + V(x).
            scores: Float32[Tensor, "B C"] = one_step_scores(
                network, obs, m, env.bin_size, score_chunk
            )

            # 2. Record each state and its legal candidates. nonzero lists the
            # (bin, candidate) pairs in row-major order, so each bin's
            # candidates are contiguous and the bins come in order.
            pairs: Int64[Tensor, "n 2"] = obs.valid.nonzero()
            bin_index, candidate_index = pairs[:, 0], pairs[:, 1]
            item_index, _, _, _ = candidate_parts_from_index(
                candidate_index, m, max_items
            )
            boxes_parts.append(obs.boxes.to(storage_device, copy=True))
            count_parts.append(obs.count.to(storage_device, copy=True))
            items_parts.append(obs.items.to(storage_device, copy=True))
            candidate_parts.append(
                obs.candidates[bin_index, candidate_index].to(storage_device)
            )
            item_index_parts.append(item_index.to(storage_device))
            score_parts.append(scores[bin_index, candidate_index].to(storage_device))
            valid_count_parts.append(obs.valid.sum(dim=1).to(storage_device))

            # 3. Act epsilon-greedily in every bin.
            actions: Int64[Tensor, " B"] = epsilon_greedy_actions(
                obs, scores, epsilon, rng
            )
            obs, _, done = env.step(actions)

            # 4. Record the episodes that ended, then restart their bins.
            if done.any():
                finished_fill.append(env.fill_ratio[done].cpu())
                finished_full.append((obs.count[done] == max_items).cpu())
                obs = env.reset(done)

    # 5. Pack: offsets[i] is where state i's candidates start.
    valid_count: Int64[Tensor, " N"] = torch.cat(valid_count_parts)
    offsets: Int64[Tensor, " N+1"] = torch.zeros(
        len(valid_count) + 1, dtype=torch.int64, device=valid_count.device
    )
    offsets[1:] = valid_count.cumsum(dim=0)
    dataset = PlacerDataset(
        boxes=torch.cat(boxes_parts),
        count=torch.cat(count_parts),
        items=torch.cat(items_parts),
        valid_candidates=torch.cat(candidate_parts),
        valid_item_index=torch.cat(item_index_parts),
        valid_scores=torch.cat(score_parts),
        offsets=offsets,
    )

    fill = torch.cat(finished_fill) if finished_fill else torch.zeros(0)
    full = (
        torch.cat(finished_full) if finished_full else torch.zeros(0, dtype=torch.bool)
    )
    stats = CollectionStats(
        episodes_finished=len(fill),
        full_list_episodes=int(full.sum()),
        mean_finished_fill=float(fill.mean()) if len(fill) > 0 else None,
    )
    return dataset, stats
