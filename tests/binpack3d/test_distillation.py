"""Teacher supervision must stay attached to the right placement or item."""

import torch

from binpack3d.distillation.loss import distillation_kl_loss
from binpack3d.distillation.placer_dataset import collect_placer_dataset
from binpack3d.distillation.placer_training import gather_placer_batch
from binpack3d.env.candidates import landed_candidates
from binpack3d.env.environment import BinPackingEnv, Observation
from binpack3d.env.generators import UniformGenerator
from binpack3d.policy_iteration.acting import one_step_scores
from binpack3d.policy_iteration.value import ValueNetwork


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
