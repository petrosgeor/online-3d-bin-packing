# binpack2d

2D online bin packing as a reinforcement learning environment, written from scratch in PyTorch.

Rectangles with integer sides arrive one at a time and go into a single W x H grid. The agent sees the next k items and may place any of the first m. The reward is the area placed, so an episode's return is its fill ratio. Items come either from a uniform random generator or from cutting the bin into pieces and shuffling them, in which case a perfect packing exists.

## Status

- Batched environment with action masks (`env.py`, `placement.py`).
- Afterstate value network (`value.py`) and a greedy one-step lookahead policy over it (`acting.py`).
- Rollout collection with Monte Carlo targets (`collection.py`) and evaluation on fixed item sequences (`evaluation.py`).
- Training loop (`training.py`) in progress.

## Usage

```python
import torch
from binpack2d import BinPackingEnv, CuttingGenerator

env = BinPackingEnv(
    batch_size=8,
    height=10,
    width=10,
    lookahead=3,
    selection_window=2,
    generator=CuttingGenerator(num_items=12),
    seed=0,
)
obs = env.reset()  # obs.grid (B, H, W), obs.items (B, k, 2), obs.mask (B, m, H, W)

actions = torch.zeros(8, 3, dtype=torch.int64)  # (item_index, row, col) per bin
obs, reward, done = env.step(actions)  # raises ValueError on an invalid action
obs = env.reset(done)  # finished bins must be reset before the next step
```

For a given seed, bin b's j-th episode always gets the same item sequence, whatever the lookahead, selection window, policy or reset schedule.

## Development

```bash
uv sync
uv run pytest
uv run ruff check . && uv run ruff format --check .
```
