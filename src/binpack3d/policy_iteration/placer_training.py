"""Offline distillation training and single-pass acting for ``PlacerNetwork``."""

from dataclasses import dataclass
from pathlib import Path

import torch
from jaxtyping import Bool, Float32, Int64
from torch import Tensor
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.tensorboard import SummaryWriter

from binpack3d.env.candidates import snap_to_lattice
from binpack3d.env.environment import Observation
from binpack3d.evaluation import EvaluationSet, evaluate
from binpack3d.policy_iteration.distillation import PolicyDataset
from binpack3d.policy_iteration.placer import PlacerNetwork

TIE_TOLERANCE = 1e-6
"""Two teacher Q_1 scores within this gap count as tied."""


@dataclass(frozen=True)
class PlacerBatch:
    """One padded minibatch of ``B`` states and their legal candidates."""

    boxes: Float32[Tensor, "B n 6"]
    """Placed boxes, trimmed to ``n = max(count)`` rows for this batch."""
    count: Int64[Tensor, " B"]
    """Number of placed boxes in each state."""
    items: Float32[Tensor, "B k 3"]
    """The ``k`` visible window items of each state."""
    active_item: Int64[Tensor, " B"]
    """Window slot ``0 .. k - 1`` of the item being placed."""
    candidates: Float32[Tensor, "B C 6"]
    """Legal landed boxes, padded to ``C``, the batch's largest candidate count."""
    scores: Float32[Tensor, "B C"]
    """Teacher ``Q_1(s, a) = r + V(x)`` per candidate, ``-inf`` on padding."""
    valid: Bool[Tensor, "B C"]
    """``True`` on real legal candidates, ``False`` on padding."""


@dataclass(frozen=True)
class PlacerMetrics:
    """Offline distillation metrics of a placer network on a ``PolicyDataset``."""

    kl: float
    """Mean KL divergence between the soft teacher target and the placer."""
    regret: float
    """Mean one-step value regret ``max_c Q_1(s, c) - Q_1(s, argmax z)``."""
    top1: float
    """Fraction of states where the placer picks a teacher winner (tie-safe)."""
    top5: float
    """Fraction of states where the placer's pick lies in the teacher's top 5."""


def gather_placer_batch(
    dataset: PolicyDataset,
    indices: Int64[Tensor, " B"],
    device: torch.device | str,
) -> PlacerBatch:
    """Gather ``B`` states from a CSR-packed ``PolicyDataset`` into a compact batch.

    Slices ``boxes`` on the dataset's storage device to the batch's largest
    ``count`` before moving to ``device``, and pads candidates only to the
    batch's largest legal candidate count.

    Raises:
        ValueError: if ``indices`` is empty, a state has no legal candidates,
            or a state mixes candidates from more than one window item slot.
    """
    if indices.numel() == 0:
        raise ValueError("indices must contain at least one state")

    storage = dataset.count.device
    idx: Int64[Tensor, " B"] = indices.to(storage)

    starts: Int64[Tensor, " B"] = dataset.offsets[idx]
    lengths: Int64[Tensor, " B"] = dataset.offsets[idx + 1] - starts
    if (lengths < 1).any():
        raise ValueError("every state in PolicyDataset must have at least 1 candidate")

    max_cands = int(lengths.max())
    pos: Int64[Tensor, " C"] = torch.arange(max_cands, device=storage)
    valid: Bool[Tensor, "B C"] = pos[None, :] < lengths[:, None]

    # Clamp padded positions to stay in bounds; masked out immediately below.
    total_valid = len(dataset.valid_scores)
    flat_idx: Int64[Tensor, "B C"] = (starts[:, None] + pos[None, :]).clamp_max(
        total_valid - 1
    )

    active_item: Int64[Tensor, " B"] = dataset.valid_item_index[starts]
    cand_items: Int64[Tensor, "B C"] = dataset.valid_item_index[flat_idx]
    if not ((~valid) | (cand_items == active_item[:, None])).all():
        raise ValueError(
            "each state in PolicyDataset must hold candidates for a single item "
            "slot (m = 1); split multi-item states by valid_item_index first"
        )

    count: Int64[Tensor, " B"] = dataset.count[idx]
    n = int(count.max())
    boxes: Float32[Tensor, "B n 6"] = dataset.boxes[idx, :n]
    items: Float32[Tensor, "B k 3"] = dataset.items[idx]
    candidates: Float32[Tensor, "B C 6"] = torch.where(
        valid[:, :, None], dataset.valid_candidates[flat_idx], 0.0
    )
    scores: Float32[Tensor, "B C"] = dataset.valid_scores[flat_idx].masked_fill(
        ~valid, -torch.inf
    )

    return PlacerBatch(
        boxes=boxes.to(device),
        count=count.to(device),
        items=items.to(device),
        active_item=active_item.to(device),
        candidates=candidates.to(device),
        scores=scores.to(device),
        valid=valid.to(device),
    )


def placer_kl_loss(
    logits: Float32[Tensor, "B C"],
    scores: Float32[Tensor, "B C"],
    valid: Bool[Tensor, "B C"],
    temperature: float,
) -> Float32[Tensor, ""]:
    """Mean KL divergence ``KL(p_beta || pi_phi)`` over valid candidates.

    When ``temperature > 0``, ``p_beta = softmax(scores / temperature)`` over
    valid candidates. When ``temperature == 0``, ``p_0`` splits probability
    mass uniformly across all candidates tied for the maximum ``scores`` entry
    (tie-safe hard cross-entropy).

    Raises:
        ValueError: if ``temperature < 0`` or a state has no valid candidate.
    """
    if temperature < 0.0:
        raise ValueError(f"temperature must be non-negative, got {temperature}")
    if not valid.any(dim=-1).all():
        raise ValueError("every state must have at least one valid candidate")

    masked_logits: Float32[Tensor, "B C"] = logits.masked_fill(~valid, -torch.inf)
    masked_scores: Float32[Tensor, "B C"] = scores.masked_fill(~valid, -torch.inf)

    if temperature > 0.0:
        scaled: Float32[Tensor, "B C"] = masked_scores / temperature
        target: Float32[Tensor, "B C"] = torch.softmax(scaled, dim=-1)
        log_target: Float32[Tensor, "B C"] = torch.log_softmax(scaled, dim=-1)
    else:
        best: Float32[Tensor, "B 1"] = masked_scores.max(dim=-1, keepdim=True).values
        is_best: Bool[Tensor, "B C"] = valid & (masked_scores >= best - TIE_TOLERANCE)
        target = is_best.float() / is_best.sum(dim=-1, keepdim=True).float()
        log_target = torch.where(
            is_best, torch.log(target.clamp_min(1e-30)), torch.zeros_like(target)
        )

    log_probs: Float32[Tensor, "B C"] = torch.log_softmax(masked_logits, dim=-1)
    # Use torch.where so padded entries (target == 0, log_probs == -inf) never
    # evaluate 0 * (-inf) = NaN.
    terms: Float32[Tensor, "B C"] = torch.where(
        target > 0, target * (log_target - log_probs), torch.zeros_like(log_probs)
    )
    return terms.sum(dim=-1).mean()


def placer_actions(
    network: PlacerNetwork,
    obs: Observation,
    bin_size: Float32[Tensor, " 3"],
    item_slot: int = 0,
    selection_window: int = 1,
) -> Int64[Tensor, " B"]:
    """Pick each bin's highest-logit legal placement for ``item_slot`` in one pass.

    Returns flat candidate indices into ``obs.candidates`` ready for
    ``env.step``. Runs without gradients; ``network`` must be on the device of
    ``obs``.

    Raises:
        ValueError: if ``selection_window < 1``, ``item_slot`` is out of range,
            ``obs.valid`` does not divide evenly by ``selection_window``, or any
            bin has no legal candidate for ``item_slot``.
    """
    if selection_window < 1:
        raise ValueError(f"selection_window must be at least 1, got {selection_window}")
    if not 0 <= item_slot < selection_window:
        raise ValueError(
            f"item_slot must be in 0..{selection_window - 1}, got {item_slot}"
        )
    if item_slot >= network.lookahead:
        raise ValueError(
            f"item_slot ({item_slot}) must be < network.lookahead ({network.lookahead})"
        )
    if obs.valid.shape[1] % selection_window != 0:
        raise ValueError(
            f"candidate table width ({obs.valid.shape[1]}) is not divisible by "
            f"selection_window ({selection_window})"
        )

    B = obs.boxes.shape[0]
    device = obs.boxes.device
    c_per_item = obs.valid.shape[1] // selection_window
    start = item_slot * c_per_item
    stop = start + c_per_item

    slot_valid: Bool[Tensor, "B c_item"] = obs.valid[:, start:stop]
    slot_cands: Float32[Tensor, "B c_item 6"] = obs.candidates[:, start:stop]

    has_valid: Bool[Tensor, " B"] = slot_valid.any(dim=1)
    if not has_valid.all():
        bins = (~has_valid).nonzero().flatten().tolist()
        raise ValueError(
            f"bins {bins} have no valid candidate for item_slot {item_slot}"
        )

    # Pack each bin's legal candidates contiguously up to max_cands.
    pairs: Int64[Tensor, "N 2"] = slot_valid.nonzero()
    bin_idx: Int64[Tensor, " N"] = pairs[:, 0]
    local_idx: Int64[Tensor, " N"] = pairs[:, 1]
    lengths: Int64[Tensor, " B"] = slot_valid.sum(dim=1)
    max_cands = int(lengths.max())
    starts: Int64[Tensor, " B"] = lengths.cumsum(dim=0) - lengths

    pos: Int64[Tensor, " C"] = torch.arange(max_cands, device=device)
    cand_valid: Bool[Tensor, "B C"] = pos[None, :] < lengths[:, None]
    flat_pos: Int64[Tensor, "B C"] = (starts[:, None] + pos[None, :]).clamp_max(
        len(pairs) - 1
    )
    cand_flat_idx: Int64[Tensor, "B C"] = start + local_idx[flat_pos]
    cand_boxes: Float32[Tensor, "B C 6"] = torch.where(
        cand_valid[:, :, None],
        slot_cands[bin_idx[flat_pos], local_idx[flat_pos]],
        0.0,
    )
    active_item: Int64[Tensor, " B"] = torch.full(
        (B,), item_slot, dtype=torch.int64, device=device
    )

    with torch.no_grad():
        logits: Float32[Tensor, "B C"] = network(
            obs.boxes,
            obs.count,
            obs.items,
            active_item,
            cand_boxes,
            cand_valid,
            bin_size,
        )
        best: Int64[Tensor, " B"] = logits.argmax(dim=-1)
    return cand_flat_idx[torch.arange(B, device=device), best]


def fit_placer_epoch(
    network: PlacerNetwork,
    optimizer: torch.optim.Optimizer,
    dataset: PolicyDataset,
    bin_size: Float32[Tensor, " 3"],
    batch_size: int,
    temperature: float,
    generator: torch.Generator,
) -> float:
    """Run one shuffled epoch of KL distillation over ``dataset``.

    Returns the sample-weighted mean KL loss across all ``N`` states.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}")

    device = next(network.parameters()).device
    bin_size_dev: Float32[Tensor, " 3"] = bin_size.to(device)
    num_states = dataset.num_states
    order: Int64[Tensor, " N"] = torch.randperm(num_states, generator=generator)

    network.train()
    total_loss = 0.0
    for start in range(0, num_states, batch_size):
        indices: Int64[Tensor, " B"] = order[start : start + batch_size]
        batch = gather_placer_batch(dataset, indices, device)

        optimizer.zero_grad()
        logits: Float32[Tensor, "B C"] = network(
            batch.boxes,
            batch.count,
            batch.items,
            batch.active_item,
            batch.candidates,
            batch.valid,
            bin_size_dev,
        )
        loss: Float32[Tensor, ""] = placer_kl_loss(
            logits, batch.scores, batch.valid, temperature
        )
        loss.backward()
        optimizer.step()

        total_loss += float(loss.detach()) * len(indices)

    return total_loss / num_states


def evaluate_placer_dataset(
    network: PlacerNetwork,
    dataset: PolicyDataset,
    bin_size: Float32[Tensor, " 3"],
    batch_size: int,
    temperature: float,
) -> PlacerMetrics:
    """Measure KL loss, one-step value regret, top-1 and top-5 accuracy on ``dataset``."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}")

    device = next(network.parameters()).device
    bin_size_dev: Float32[Tensor, " 3"] = bin_size.to(device)
    num_states = dataset.num_states

    network.eval()
    total_kl = 0.0
    total_regret = 0.0
    total_top1 = 0.0
    total_top5 = 0.0

    with torch.no_grad():
        for start in range(0, num_states, batch_size):
            end = min(start + batch_size, num_states)
            indices: Int64[Tensor, " B"] = torch.arange(start, end, dtype=torch.int64)
            batch = gather_placer_batch(dataset, indices, device)
            B = len(indices)

            logits: Float32[Tensor, "B C"] = network(
                batch.boxes,
                batch.count,
                batch.items,
                batch.active_item,
                batch.candidates,
                batch.valid,
                bin_size_dev,
            )
            kl = placer_kl_loss(logits, batch.scores, batch.valid, temperature)

            best_score: Float32[Tensor, " B"] = batch.scores.max(dim=-1).values
            chosen: Int64[Tensor, " B"] = logits.argmax(dim=-1)
            chosen_score: Float32[Tensor, " B"] = batch.scores[
                torch.arange(B, device=device), chosen
            ]
            regret: Float32[Tensor, " B"] = (best_score - chosen_score).clamp_min(0.0)
            top1: Float32[Tensor, " B"] = (
                chosen_score >= best_score - TIE_TOLERANCE
            ).float()

            k_top = min(5, batch.scores.shape[1])
            fifth_score: Float32[Tensor, " B"] = batch.scores.topk(
                k_top, dim=-1
            ).values[:, -1]
            top5: Float32[Tensor, " B"] = (
                chosen_score >= fifth_score - TIE_TOLERANCE
            ).float()

            total_kl += float(kl) * B
            total_regret += float(regret.sum())
            total_top1 += float(top1.sum())
            total_top5 += float(top5.sum())

    return PlacerMetrics(
        kl=total_kl / num_states,
        regret=total_regret / num_states,
        top1=total_top1 / num_states,
        top5=total_top5 / num_states,
    )


def train_placer(
    network: PlacerNetwork,
    optimizer: torch.optim.Optimizer,
    train_data: PolicyDataset,
    val_data: PolicyDataset,
    bin_size: Float32[Tensor, " 3"],
    epochs: int,
    batch_size: int,
    temperature: float,
    generator: torch.Generator,
    writer: SummaryWriter,
    scheduler: LRScheduler | None = None,
    eval_set: EvaluationSet | None = None,
    eval_every: int = 2,
    checkpoint_dir: Path | None = None,
    save_every: int = 5,
) -> None:
    """Train ``network`` offline on ``train_data`` with validation, online eval and checkpoints."""
    for name, value in (
        ("epochs", epochs),
        ("batch_size", batch_size),
        ("eval_every", eval_every),
        ("save_every", save_every),
    ):
        if value < 1:
            raise ValueError(f"{name} must be at least 1, got {value}")
    if temperature < 0.0:
        raise ValueError(f"temperature must be non-negative, got {temperature}")
    if train_data.items.shape[1] != network.lookahead:
        raise ValueError(
            f"train_data has lookahead {train_data.items.shape[1]}, "
            f"network has {network.lookahead}"
        )
    if val_data.items.shape[1] != network.lookahead:
        raise ValueError(
            f"val_data has lookahead {val_data.items.shape[1]}, "
            f"network has {network.lookahead}"
        )

    device = next(network.parameters()).device
    eval_bin_size: Float32[Tensor, " 3"] | None = None
    if eval_set is not None:
        eval_bin_size = snap_to_lattice(
            torch.tensor(eval_set.bin_size, dtype=torch.float32, device=device),
            eval_set.tolerance,
        )

    def run_online_eval(step: int) -> float | None:
        if eval_set is None or eval_bin_size is None:
            return None
        snapped_eval_bin: Float32[Tensor, " 3"] = eval_bin_size
        network.eval()

        def policy(obs: Observation) -> Int64[Tensor, " B"]:
            return placer_actions(network, obs, snapped_eval_bin)

        result = evaluate(
            eval_set,
            policy,
            lookahead=network.lookahead,
            selection_window=1,
            device=device,
        )
        mean_fill = float(result.fill.mean())
        full_share = float(result.full_list.float().mean())
        writer.add_scalar("eval/fill", mean_fill, step)
        writer.add_scalar("eval/full_list", full_share, step)
        return mean_fill

    def log_val(metrics: PlacerMetrics, step: int) -> None:
        writer.add_scalar("val/kl", metrics.kl, step)
        writer.add_scalar("val/regret", metrics.regret, step)
        writer.add_scalar("val/top1", metrics.top1, step)
        writer.add_scalar("val/top5", metrics.top5, step)

    # Epoch 0: baseline before any gradient updates.
    init_val = evaluate_placer_dataset(
        network, val_data, bin_size, batch_size, temperature
    )
    log_val(init_val, 0)
    init_fill = run_online_eval(0)
    best_fill = -float("inf")
    fill_str = f" eval_fill={init_fill:.4f}" if init_fill is not None else ""
    print(
        f"epoch 0/{epochs}: val_kl={init_val.kl:.4f} regret={init_val.regret:.5f} "
        f"top1={init_val.top1:.3f} top5={init_val.top5:.3f}{fill_str}",
        flush=True,
    )

    for epoch in range(1, epochs + 1):
        lr = float(optimizer.param_groups[0]["lr"])
        train_kl = fit_placer_epoch(
            network,
            optimizer,
            train_data,
            bin_size,
            batch_size,
            temperature,
            generator,
        )
        if scheduler is not None:
            scheduler.step()

        val_metrics = evaluate_placer_dataset(
            network, val_data, bin_size, batch_size, temperature
        )
        writer.add_scalar("train/kl", train_kl, epoch)
        writer.add_scalar("train/lr", lr, epoch)
        log_val(val_metrics, epoch)

        eval_fill: float | None = None
        if eval_set is not None and (epoch % eval_every == 0 or epoch == epochs):
            eval_fill = run_online_eval(epoch)
            if (
                checkpoint_dir is not None
                and eval_fill is not None
                and eval_fill > best_fill
            ):
                best_fill = eval_fill
                torch.save(network.state_dict(), checkpoint_dir / "network_best.pt")

        if checkpoint_dir is not None and epoch % save_every == 0:
            weights = network.state_dict()
            torch.save(weights, checkpoint_dir / f"network_epoch_{epoch}.pt")
            torch.save(weights, checkpoint_dir / "network.pt")

        fill_str = f" eval_fill={eval_fill:.4f}" if eval_fill is not None else ""
        print(
            f"epoch {epoch}/{epochs}: train_kl={train_kl:.4f} val_kl={val_metrics.kl:.4f} "
            f"regret={val_metrics.regret:.5f} top1={val_metrics.top1:.3f} "
            f"top5={val_metrics.top5:.3f} lr={lr:.2e}{fill_str}",
            flush=True,
        )

    if checkpoint_dir is not None and epochs % save_every != 0:
        torch.save(network.state_dict(), checkpoint_dir / "network.pt")
