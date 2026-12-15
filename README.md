# Online 3D bin packing

Boxes arrive one at a time. Once a box lands, it stays put. A placement that
fills a gap now can leave too little room for the next box. How far ahead
should the agent plan, and which choices can it leave to a learned policy?

This project implements the packing environment, approximate policy iteration,
policy distillation and planning in PyTorch.

## Searching over box order

The agent sees ten boxes and can pack any one of them. A learned placer
proposes one position per box. The planner searches over the first few box
choices, then a learned selector chooses the remaining boxes in each simulated
sequence. A value network estimates the fill beyond that horizon. The agent
executes the first placement and replans after the next arrival.

With three choices ahead, how much does searching the last choice help?

| Choices searched | Choices made by the selector | Maximum leaves | Mean fill |
|---:|---:|---:|---:|
| 3 | 0 | 1,000 | 74.83% |
| 2 | 1 | 100 | 74.87% |
| 1 | 2 | 10 | 74.22% |

Letting the selector make the last choice changed mean fill by
+0.04 ± 0.11 percentage points. Giving it the second choice as well cost
0.65 ± 0.11 points. The errors are paired standard errors over 256 fixed
episodes with one training seed. Leaf counts bound the size of the search
tree. They do not measure runtime.

## Try the environment

Install [uv](https://docs.astral.sh/uv/) and run `uv sync --locked` from the
repository root. Run the following in `uv run python` to pack the first valid
candidate in each of eight bins.

```python
from binpack3d import BinPackingEnv, UniformGenerator

env = BinPackingEnv(
    batch_size=8,
    bin_size=(1.2, 0.8, 2.0),
    max_items=240,
    lookahead=10,
    selection_window=10,
    generator=UniformGenerator(min_size=0.1, max_size=0.4),
    seed=0,
)
obs = env.reset()
actions = obs.valid.int().argmax(dim=1)
obs, reward, done = env.step(actions)
print(reward)  # Fraction of each bin filled by this placement
```

The agent sees the next `lookahead` boxes and can choose among the first
`selection_window`. Each action indexes a row of `obs.candidates` containing
the landed box coordinates. The [candidate generator](src/binpack3d/env/candidates.py)
aligns box corners with points on the floor and packed boxes. A bin can run
out of candidates even when a placement elsewhere would fit. Boxes stay
axis-aligned with fixed orientation. Overhang is allowed and stability is
not modelled.

## Reproduce the box-order comparison

The full study requires training the models first. Checkpoints, datasets and
logs are generated under `runs/binpack3d/` and are excluded from Git. Run the
following stages in order on a GPU machine, one job at a time. Use a host
`tmux` session for long runs. The shell queues leave an interactive shell open
when they finish.

First train a value network with fixed box order, then distill its placement
scores into the placer.

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
uv run python scripts/binpack3d/training/train_value.py \
  --run-name pallet-2m-k10/m1 --lookahead 10 --selection-window 1 \
  --bin-height 2.0 --max-items 240 --rounds 400
bash experiments/placer_distillation/run.sh
```

Use the frozen placer to train a second value network with ten selectable
boxes. Collect its box scores and train the selector on those decisions.

```bash
uv run python scripts/binpack3d/training/train_value.py \
  --run-name pallet-2m-k10/m10 --lookahead 10 --selection-window 10 \
  --bin-height 2.0 --max-items 240 --rounds 400 \
  --placer runs/binpack3d/placer/pallet-2m-k10-m1/network.pt
uv run python scripts/binpack3d/collection/collect_selector_data.py \
  --run-dir runs/binpack3d/pallet-2m-k10/m10 --out-name pallet-2m-k10-m10
uv run python scripts/binpack3d/training/train_selector.py \
  --data-dir runs/binpack3d/selector-data/pallet-2m-k10-m10 \
  --run-name selector/pallet-2m-k10-m10 --temperature 0.003
```

Run the search and rollout queues separately. Each writes one `result.json`
per configuration with episode fills in evaluation order. The plotting script
pairs these outcomes against full search at the same horizon.

```bash
bash experiments/box_lookahead/run.sh
bash experiments/box_lookahead/run_neural_rollout.sh
uv run python experiments/box_lookahead/figure_neural_rollout.py
```

The comparison figure is written to
`figures/binpack3d/pallet-2m-k10/box_order_rollout.pdf`.

## Development

The [3D implementation](src/binpack3d/) and [tests](tests/binpack3d/) are
organized by component. The earlier [2D environment](src/binpack2d/) uses
an integer grid and is kept as a reference.

```bash
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
uv run pyright
```
