"""Offline selector distillation and evaluation with a frozen placer."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from jaxtyping import Float32, Int64
from torch import Tensor
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.tensorboard import SummaryWriter

from binpack3d.distillation.loss import TIE_TOLERANCE, distillation_kl_loss
from binpack3d.distillation.selector_dataset import SelectorDataset
from binpack3d.env.candidates import snap_to_lattice
from binpack3d.env.environment import Observation
from binpack3d.evaluation import EvaluationSet, evaluate
from binpack3d.policies.factorized import factorized_actions
from binpack3d.policies.placer import PlacerNetwork
from binpack3d.policies.selector import SelectorNetwork


@dataclass(frozen=True)
class SelectorMetrics:
    """Mean KL, one-step value regret and tie-aware accuracy on genuine choices."""

    kl: float
    regret: float
    top1: float


def gather_selector_batch(
    dataset: SelectorDataset,
    indices: Int64[Tensor, " B"],
    device: torch.device | str,
) -> SelectorDataset:
    """Gather states and item scores, trimming unused box rows before transfer."""
    count = dataset.count[indices]
    n = int(count.max())
    return SelectorDataset(
        boxes=dataset.boxes[indices, :n].to(device),
        count=count.to(device),
        items=dataset.items[indices].to(device),
        feasible=dataset.feasible[indices].to(device),
        scores=dataset.scores[indices].to(device),
    )


def fit_selector_epoch(
    selector: SelectorNetwork,
    optimizer: torch.optim.Optimizer,
    dataset: SelectorDataset,
    bin_size: Float32[Tensor, " 3"],
    batch_size: int,
    temperature: float,
    generator: torch.Generator,
) -> float:
    """Shuffle the non-forced decisions and return their sample-weighted mean KL."""
    selector.train()
    device = next(selector.parameters()).device
    bin_size = bin_size.to(device)
    rows = dataset.decision_indices
    order = rows[torch.randperm(len(rows), generator=generator)]

    total_kl = torch.zeros((), device=device)
    for indices in order.split(batch_size):
        batch = gather_selector_batch(dataset, indices, device)
        optimizer.zero_grad()
        logits = selector(
            batch.boxes, batch.count, batch.items, batch.feasible, bin_size
        )
        loss = distillation_kl_loss(logits, batch.scores, batch.feasible, temperature)
        loss.backward()
        optimizer.step()
        total_kl += loss.detach() * len(indices)
    return float(total_kl / len(rows))


@torch.no_grad()
def evaluate_selector_dataset(
    selector: SelectorNetwork,
    dataset: SelectorDataset,
    bin_size: Float32[Tensor, " 3"],
    batch_size: int,
    temperature: float,
) -> SelectorMetrics:
    """Compare the selector's distribution and greedy choices with the teacher."""
    selector.eval()
    device = next(selector.parameters()).device
    bin_size = bin_size.to(device)
    rows = dataset.decision_indices
    total_kl = torch.zeros((), device=device)
    total_regret = torch.zeros((), device=device)
    correct = torch.zeros((), dtype=torch.int64, device=device)
    for indices in rows.split(batch_size):
        batch = gather_selector_batch(dataset, indices, device)
        logits = selector(
            batch.boxes, batch.count, batch.items, batch.feasible, bin_size
        )
        kl = distillation_kl_loss(logits, batch.scores, batch.feasible, temperature)

        chosen = logits.argmax(dim=1, keepdim=True)
        chosen_score = batch.scores.gather(1, chosen).squeeze(1)
        best = batch.scores.amax(dim=1)
        total_kl += kl * len(indices)
        total_regret += (best - chosen_score).sum()
        correct += (chosen_score >= best - TIE_TOLERANCE).sum()

    n = len(rows)
    return SelectorMetrics(
        float(total_kl) / n, float(total_regret) / n, int(correct) / n
    )


def train_selector(
    selector: SelectorNetwork,
    placer: PlacerNetwork,
    optimizer: torch.optim.Optimizer,
    train_data: SelectorDataset,
    val_data: SelectorDataset,
    eval_set: EvaluationSet,
    epochs: int,
    batch_size: int,
    temperature: float,
    generator: torch.Generator,
    writer: SummaryWriter,
    checkpoint_dir: Path,
    scheduler: LRScheduler | None = None,
    eval_every: int = 2,
    save_every: int = 5,
) -> None:
    """Distill the selector and periodically play the factorized policy on fixed episodes."""
    if min(epochs, batch_size, eval_every, save_every) < 1:
        raise ValueError(
            "epochs, batch_size, eval_every and save_every must be positive"
        )
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and non-negative")
    k, m = selector.lookahead, selector.selection_window
    for name, data in (("train", train_data), ("validation", val_data)):
        if data.items.shape[1] != k or data.feasible.shape[1] != m:
            raise ValueError(f"{name} split does not match the selector's k and m")
        if not len(data.decision_indices):
            raise ValueError(f"{name} split contains no states with a choice of items")

    device = next(selector.parameters()).device
    bin_size = snap_to_lattice(
        torch.tensor(eval_set.bin_size, dtype=torch.float32, device=device),
        eval_set.tolerance,
    )
    placer.eval()
    placer.requires_grad_(False)

    def policy(obs: Observation) -> Int64[Tensor, " B"]:
        return factorized_actions(selector, placer, obs, bin_size)

    evaluations: dict[int, dict[str, float | list[float]]] = {}
    for epoch in range(epochs + 1):
        # Epoch zero measures the initialized selector before the first update.
        message = f"epoch {epoch}/{epochs}:"
        if epoch > 0:
            lr = float(optimizer.param_groups[0]["lr"])
            train_kl = fit_selector_epoch(
                selector,
                optimizer,
                train_data,
                bin_size,
                batch_size,
                temperature,
                generator,
            )
            if scheduler is not None:
                scheduler.step()
            writer.add_scalar("train/kl", train_kl, epoch)
            writer.add_scalar("train/lr", lr, epoch)
            message += f" train_kl={train_kl:.5f} lr={lr:.2e}"

            if epoch % save_every == 0 or epoch == epochs:
                weights = selector.state_dict()
                if epoch % save_every == 0:
                    torch.save(weights, checkpoint_dir / f"network_epoch_{epoch}.pt")
                torch.save(weights, checkpoint_dir / "network.pt")

        val = evaluate_selector_dataset(
            selector, val_data, bin_size, batch_size, temperature
        )
        writer.add_scalar("val/kl", val.kl, epoch)
        writer.add_scalar("val/regret", val.regret, epoch)
        writer.add_scalar("val/top1", val.top1, epoch)
        message += f" val_kl={val.kl:.5f} regret={val.regret:.6f} top1={val.top1:.3f}"

        if epoch % eval_every == 0 or epoch == epochs:
            with torch.no_grad():
                result = evaluate(
                    eval_set, policy, lookahead=k, selection_window=m, device=device
                )
            mean_fill = float(result.fill.mean())
            full_list = float(result.full_list.float().mean())
            writer.add_scalar("eval/fill", mean_fill, epoch)
            writer.add_scalar("eval/full_list", full_list, epoch)
            # Keep episode order for paired comparisons against the teacher.
            evaluations[epoch] = {
                "mean_fill": mean_fill,
                "full_list": full_list,
                "fills": result.fill.tolist(),
            }
            (checkpoint_dir / "evaluation.json").write_text(
                json.dumps(evaluations, indent=2) + "\n"
            )
            message += f" eval_fill={mean_fill:.4f} full_list={full_list:.4f}"
        print(message, flush=True)
