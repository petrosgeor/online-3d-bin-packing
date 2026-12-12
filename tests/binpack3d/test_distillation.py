"""Teacher supervision must stay attached to the right placement or item."""

import pytest
import torch

from binpack3d.distillation.loss import distillation_kl_loss
from binpack3d.distillation.placer_dataset import collect_placer_dataset
from binpack3d.distillation.placer_training import gather_placer_batch
from binpack3d.distillation.selector_dataset import (
    collect_selector_dataset,
    epsilon_greedy_items,
)
from binpack3d.env.candidates import landed_candidates
from binpack3d.env.environment import BinPackingEnv, Observation
from binpack3d.env.generators import UniformGenerator
from binpack3d.policies.placer import PlacerNetwork, placer_actions
from binpack3d.policy_iteration.acting import one_step_scores
from binpack3d.policy_iteration.value import ValueNetwork


@pytest.mark.parametrize("epsilon", [0.0, 1.0])
def test_selector_labels_and_executed_proposals(device: str, epsilon: float) -> None:
    env = BinPackingEnv(
        batch_size=2,
        bin_size=(1.0, 1.0, 1.0),
        max_items=4,
        lookahead=3,
        selection_window=2,
        generator=UniformGenerator(0.1, 0.3),
        device=device,
    )
    torch.manual_seed(0)
    teacher = ValueNetwork(3, 2, width=16, feedforward_width=32).to(device)
    placer = PlacerNetwork(3, width=16, feedforward_width=32).to(device)
    data, _ = collect_selector_dataset(
        teacher, placer, env, 3, epsilon, 64, torch.Generator().manual_seed(7)
    )

    # Independently score every legal placement, then read the two proposals.
    boxes, count, items = (
        data.boxes.to(device),
        data.count.to(device),
        data.items.to(device),
    )
    candidates, valid = landed_candidates(
        boxes, count, items[:, :2], env.bin_size, env.tolerance
    )
    obs = Observation(boxes, count, items, candidates, valid)
    scores = one_step_scores(teacher, obs, 2, env.bin_size, chunk_size=64)
    proposals = torch.stack(
        [placer_actions(placer, obs, env.bin_size, i, 2) for i in range(2)], dim=1
    )
    assert data.feasible.all()
    torch.testing.assert_close(data.scores, scores.gather(1, proposals).cpu())

    # Each next snapshot must contain exactly the proposal for the chosen slot.
    rng = torch.Generator().manual_seed(7)
    for t in range(2):
        rows = torch.arange(2) + 2 * t
        if epsilon == 0:
            chosen = data.scores[rows].argmax(1)
        else:
            # Replay the exploration draws with equal weight on both items.
            torch.rand(2, generator=rng)
            chosen = torch.multinomial(torch.ones(2, 2), 1, generator=rng).squeeze(1)
        actions = proposals[rows, chosen]
        torch.testing.assert_close(
            data.boxes[rows + 2, t], candidates[rows, actions].cpu()
        )


def test_selector_preserves_forced_choices_across_resets(device: str) -> None:
    env = BinPackingEnv(
        batch_size=2,
        bin_size=(0.88, 0.88, 0.88),
        max_items=2,
        lookahead=2,
        selection_window=2,
        generator=UniformGenerator(0.3, 0.8),
        seed=0,
        device=device,
    )
    torch.manual_seed(0)
    teacher = ValueNetwork(2, 2, width=16, feedforward_width=32).to(device)
    placer = PlacerNetwork(2, width=16, feedforward_width=32).to(device)
    data, stats = collect_selector_dataset(
        teacher, placer, env, 2, 1.0, 64, torch.Generator().manual_seed(0)
    )
    # The first pair cannot fit together along any axis. The second fits along x.
    assert (data.items[0].sum(0) > 0.88).all()
    assert data.items[1, :, 0].sum() < 0.88
    assert data.count.tolist() == [0, 0, 0, 1]
    assert data.feasible[3].tolist() == [True, False]
    assert data.scores[3, 0].isfinite() and data.scores[3, 1] == -torch.inf
    assert stats.episodes_finished == 2 and stats.full_list_episodes == 1


def test_exploration_is_uniform_over_feasible_items(device: str) -> None:
    # Sampling placements would give the last item 90% of the probability.
    counts = torch.tensor([[1, 0, 9]], device=device).expand(1024, -1)
    feasible = counts > 0
    scores = torch.tensor([[0.9, -torch.inf, 0.1]], device=device).expand_as(feasible)
    chosen = epsilon_greedy_items(
        scores, feasible, 1.0, torch.Generator().manual_seed(0)
    )
    assert not (chosen == 1).any()
    assert 0.45 < (chosen == 0).float().mean() < 0.55


def test_shuffled_training_batch_preserves_teacher_scores(device: str) -> None:
    env = BinPackingEnv(
        batch_size=2,
        bin_size=(1.2, 0.8, 1.0),
        max_items=8,
        lookahead=3,
        generator=UniformGenerator(0.2, 0.4),
        device=device,
    )
    torch.manual_seed(0)
    teacher = ValueNetwork(3, 1, width=16, feedforward_width=32).to(device)
    data, _ = collect_placer_dataset(
        teacher,
        env,
        steps_per_bin=4,
        epsilon=0.1,
        score_chunk=64,
        rng=torch.Generator().manual_seed(0),
    )
    # Rebuild the legal placements from the saved states in a different order.
    rows = torch.tensor([6, 1, 4, 3])
    batch = gather_placer_batch(data, rows, device)
    # The environment needs the original storage capacity. The network batch
    # trims unused rows and would make the fullest bin look terminal.
    boxes = data.boxes[rows].to(device)
    torch.testing.assert_close(batch.boxes, boxes[:, : batch.boxes.size(1)])
    assert torch.equal(batch.count, data.count[rows].to(device))
    assert torch.equal(batch.items, data.items[rows].to(device))
    candidates, valid = landed_candidates(
        boxes, batch.count, batch.items[:, :1], env.bin_size, env.tolerance
    )
    obs = Observation(boxes, batch.count, batch.items, candidates, valid)
    scores = one_step_scores(teacher, obs, 1, env.bin_size, chunk_size=7)
    assert torch.equal(batch.valid.sum(1), valid.sum(1))
    torch.testing.assert_close(batch.candidates[batch.valid], candidates[valid])
    torch.testing.assert_close(batch.scores[batch.valid], scores[valid])


def test_distillation_ignores_padding_and_splits_ties(device: str) -> None:
    scores = torch.tensor([[0.5, 0.5, 0.4, -torch.inf]], device=device)
    valid = scores.isfinite()
    # With uniform student logits the gradient is student minus teacher.
    # At zero temperature the two best placements each receive half the mass.
    for temperature in (0.05, 0.0):
        logits = torch.zeros_like(scores, requires_grad=True)
        loss = distillation_kl_loss(logits, scores, valid, temperature)
        loss.backward()
        student = scores.new_tensor([[1 / 3, 1 / 3, 1 / 3, 0]])
        teacher = (
            (scores / temperature).softmax(-1)
            if temperature
            else scores.new_tensor([[0.5, 0.5, 0, 0]])
        )
        assert loss.isfinite() and logits.grad is not None
        torch.testing.assert_close(logits.grad, student - teacher)
