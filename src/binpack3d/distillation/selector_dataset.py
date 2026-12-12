"""Distill item selection from one proposed placement per feasible item."""

from dataclasses import dataclass, fields
from functools import cached_property
from pathlib import Path

import torch
from jaxtyping import Bool, Float32, Int64
from torch import Tensor

from binpack3d.distillation.collection import CollectionStats, validate_collection
from binpack3d.env.environment import BinPackingEnv
from binpack3d.policies.placer import PlacerNetwork
from binpack3d.policy_iteration.acting import one_step_item_scores
from binpack3d.policy_iteration.value import ValueNetwork


@dataclass(frozen=True)
class SelectorDataset:
    """Pre-decision states and their one-step item scores, ordered by step then bin."""

    boxes: Float32[Tensor, "N max_items 6"]
    count: Int64[Tensor, " N"]
    items: Float32[Tensor, "N k 3"]
    """All visible items, including those still waiting."""
    feasible: Bool[Tensor, "N m"]
    """Which of the first m items have a legal placement."""
    scores: Float32[Tensor, "N m"]
    """Reward plus afterstate value at the placer's proposal, -inf if infeasible."""

    @property
    def num_states(self) -> int:
        """The number of states N."""
        return self.count.shape[0]

    @cached_property
    def decision_indices(self) -> Int64[Tensor, " N_decisions"]:
        """Rows with a genuine item choice, shared by all distillation epochs."""
        return (self.feasible.sum(dim=1) >= 2).nonzero().flatten()

    def save(self, path: Path) -> None:
        """Write the five tensors as a plain dictionary."""
        torch.save(
            {field.name: getattr(self, field.name) for field in fields(self)}, path
        )

    @classmethod
    def load(cls, path: Path) -> "SelectorDataset":
        """Read a saved dataset onto the CPU."""
        return cls(**torch.load(path, map_location="cpu", weights_only=True))


def epsilon_greedy_items(
    scores: Float32[Tensor, "B m"],
    feasible: Bool[Tensor, "B m"],
    epsilon: float,
    rng: torch.Generator,
) -> Int64[Tensor, " B"]:
    """Choose a best item or, with probability epsilon, a uniform feasible item.

    Ties go to the first slot. All draws use the seeded CPU generator.
    """
    if not 0.0 <= epsilon <= 1.0:
        raise ValueError(f"epsilon must be in 0..1, got {epsilon}")
    if not feasible.any(dim=1).all():
        raise ValueError("every bin must have at least one feasible item")
    greedy = scores.masked_fill(~feasible.to(scores.device), -torch.inf).argmax(dim=1)
    if epsilon == 0.0:
        return greedy

    explore = torch.rand(len(scores), generator=rng) < epsilon
    random_item = torch.multinomial(feasible.cpu().float(), 1, generator=rng).squeeze(1)
    return torch.where(explore.to(scores.device), random_item.to(scores.device), greedy)


def collect_selector_dataset(
    network: ValueNetwork,
    placer: PlacerNetwork,
    env: BinPackingEnv,
    steps_per_bin: int,
    epsilon: float,
    score_chunk: int,
    rng: torch.Generator,
    storage_device: torch.device | str = "cpu",
) -> tuple[SelectorDataset, CollectionStats]:
    """Record all item scores and execute the chosen item's proposed placement.

    Both teachers run in evaluation mode. Exploration changes the next state
    while preserving every teacher score at the current state. Finished bins
    restart immediately, so each bin contributes exactly steps_per_bin states.
    """
    validate_collection(network, env, steps_per_bin, epsilon, score_chunk)
    if placer.lookahead != env.lookahead:
        raise ValueError("placer and environment must have the same lookahead")
    if next(placer.parameters()).device != env.bin_size.device:
        raise ValueError("placer and environment must be on the same device")
    if rng.device.type != "cpu":
        raise ValueError("exploration requires a CPU generator")

    B, k, m = env.batch_size, env.lookahead, env.selection_window
    N = steps_per_bin * B
    # Allocate outside inference mode so training can save these inputs for backward.
    dataset = SelectorDataset(
        boxes=torch.empty(
            (N, env.max_items, 6), dtype=torch.float32, device=storage_device
        ),
        count=torch.empty(N, dtype=torch.int64, device=storage_device),
        items=torch.empty((N, k, 3), dtype=torch.float32, device=storage_device),
        feasible=torch.empty((N, m), dtype=torch.bool, device=storage_device),
        scores=torch.empty((N, m), dtype=torch.float32, device=storage_device),
    )
    finished_fill: list[Float32[Tensor, " d"]] = []
    finished_full: list[Bool[Tensor, " d"]] = []

    network.eval()
    placer.eval()
    obs = env.reset()
    with torch.inference_mode():
        for t in range(steps_per_bin):
            # 1. Evaluate exactly one proposal per feasible (bin, item) pair.
            scores, candidates = one_step_item_scores(
                network, placer, obs, m, env.bin_size, score_chunk
            )

            # 2. Capture the state before any placements or new arrivals.
            rows = slice(t * B, (t + 1) * B)
            dataset.boxes[rows].copy_(obs.boxes)
            dataset.count[rows].copy_(obs.count)
            dataset.items[rows].copy_(obs.items)
            dataset.feasible[rows].copy_(candidates >= 0)
            dataset.scores[rows].copy_(scores)

            # 3. Reuse the stored scores and mask for CPU sampling. Only the
            # chosen slots need to go back to the device holding the proposals.
            chosen = epsilon_greedy_items(
                dataset.scores[rows], dataset.feasible[rows], epsilon, rng
            )
            actions = candidates.gather(
                1, chosen.to(candidates.device)[:, None]
            ).squeeze(1)
            obs, _, done = env.step(actions)

            # 4. Read the final fill before restarting the finished bins.
            if done.any():
                finished_fill.append(env.fill_ratio[done].cpu())
                finished_full.append((obs.count[done] == env.max_items).cpu())
                obs = env.reset(done)

    return dataset, CollectionStats.from_episodes(finished_fill, finished_full)
