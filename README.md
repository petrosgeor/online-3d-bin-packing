# binpack2d

2D online bin packing as a reinforcement learning environment, written from scratch in PyTorch.

Rectangles with integer sides arrive one at a time and go into a single W x H grid. The agent sees the next k items and may place any of the first m. The reward is the area placed, so an episode's return is its fill ratio. Items come either from a uniform random generator or from cutting the bin into pieces and shuffling them, in which case a perfect packing exists.

## Status

The package has three parts: `env/` (the environment), `policies/` (the policy type) and `policy_iteration/` (the method).

- Batched environment with action masks (`env/environment.py`, `env/placement.py`).
- Afterstate value network (`policy_iteration/value.py`) and a greedy one-step lookahead policy over it (`policy_iteration/acting.py`).
- Rollout collection with Monte Carlo targets (`policy_iteration/collection.py`) and evaluation on fixed item sequences (`evaluation.py`).
- Training loop (`policy_iteration/training.py`) in progress.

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

## binpack3d

A second package in the same repository: 3D online bin packing with continuous sizes. Boxes with float sides, in metres, go into one bin of X x Y x Z. The state is the list of placed boxes, not a grid, so its memory does not depend on a spatial resolution.

The package has the same three parts as `binpack2d`: `env/` (the environment, candidate generation, placement and afterstates), `policies/` (the policy type) and `policy_iteration/` (the value network, acting, collection and fitting). The training loop and evaluation are not written yet.

Rules of the environment:

- The geometry is exact: no physics and no stability rule. A box rests on the highest box under its footprint, or on the floor. Overhang is allowed. Items are not rotated.
- All sizes and coordinates are float32 numbers snapped to a lattice of pitch `tolerance` (default 0.0001 m). Two coordinates are compared with a margin of half a pitch, so a float rounding error cannot turn two touching boxes into overlapping ones.
- Positions come from corner points: the four corners of the pallet floor and the four top-view corners of every placed box. Each point offers four placements per selectable item, one for each corner of the new box that can sit on the point.
- The reward is the placed volume as a fraction of the bin volume, so an episode's return is its fill ratio.
- A bin is done when none of its candidates is valid: either none of the first m items fits at a corner point, or the box list holds `max_items` boxes (`count == max_items`).

An action is one integer, the flat index into a candidate table of shape `(m, max_items + 1, 4, 4)`:

| axis | meaning |
|---|---|
| item | which of the first m visible items |
| source | 0 is the pallet floor, j + 1 is the box placed j-th in the episode |
| source corner | which corner of the source is the point |
| new-box corner | which corner of the new box sits on the point |

A corner of a top-view rectangle is coded as `b1 + 2 * b2`: `b1 = 1` is the high-x side and `b2 = 1` is the high-y side. `candidate_index_from_parts` and `candidate_parts_from_index` convert between the index and its four parts. A box keeps its source number for the whole episode, so an index names the same point at every step.

```python
from binpack3d import BinPackingEnv, UniformGenerator, candidate_parts_from_index

env = BinPackingEnv(
    batch_size=8,
    bin_size=(1.2, 0.8, 1.0),
    max_items=64,
    lookahead=3,
    generator=UniformGenerator(min_size=0.1, max_size=0.4),
    seed=0,
)
# obs.boxes (B, max_items, 6), obs.count (B,), obs.items (B, k, 3),
# obs.candidates (B, C, 6), obs.valid (B, C)
obs = env.reset()

actions = obs.valid.int().argmax(dim=1)  # the first valid candidate of each bin
item, source, source_corner, box_corner = candidate_parts_from_index(
    actions, selection_window=1, max_items=64
)
landed = obs.candidates[range(8), actions]  # the boxes these actions will add

obs, reward, done = env.step(actions)  # raises ValueError on an invalid index
obs = env.reset(done)  # finished bins must be reset before the next step
```

Every observation carries `candidates` and `valid` for its state, so a policy knows the legal actions and the resulting boxes before it chooses.

One limit: the corner points are a heuristic. An empty candidate list does not prove that no box fits. For example, on a 5 x 5 floor, four full-height boxes with a 1 x 3 footprint placed as a pinwheel leave a free 3 x 3 space in the centre, and none of the corners of that space is a corner point. The end of an episode therefore depends on this heuristic.

## Development

```bash
uv sync
uv run pytest
uv run ruff check . && uv run ruff format --check .
```
