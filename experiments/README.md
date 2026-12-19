# Running the 3D packing experiments

Run all commands from the **repository root**. Install [uv](https://docs.astral.sh/uv/)
and run `uv sync --locked` first. The environment example runs on CPU.
For the full experiments, use a GPU and run one job at a time in a host
`tmux` session. Run each queue separately. When it finishes, type `exit`
to return from the shell it leaves open.

Training writes settings, TensorBoard events and checkpoints under
`runs/binpack3d/`. These outputs are excluded from Git. Use fresh training
directories and keep each checkpoint with its run configuration.

## Try the environment

Run the following in `uv run python` to pack the first valid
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
the landed box coordinates. The [candidate generator](../src/binpack3d/env/candidates.py)
aligns box corners with points on the floor and packed boxes. A bin can run
out of candidates even when a placement elsewhere would fit. Boxes stay
axis-aligned with fixed orientation. Overhang is allowed and stability is
not modelled.

## Fixed-order placement

Train a separate value network for each bin height, then evaluate the frozen
policies. The `--depth` flag in `eval_rollout.py` counts rollout steps after
the current placement. The 1 m queue also runs the sampled-arrival comparison.

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
uv run python scripts/binpack3d/training/train_value.py \
  --run-name m-ablation-k6/m1 --lookahead 6 --selection-window 1 \
  --bin-height 1.0 --max-items 120 --rounds 400
uv run python scripts/binpack3d/training/train_value.py \
  --run-name pallet-2m-k6/m1 --lookahead 6 --selection-window 1 \
  --bin-height 2.0 --max-items 240 --rounds 400
bash experiments/rollout/run.sh
bash experiments/rollout/run_pallet_2m.sh
uv run python experiments/rollout/figure_learning.py
```

## Box-order planning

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

## Distribution shift

Run this after the box-order queues. The experiment uses the same value
network, placer, selector and 256 evaluation sequences. It changes each
box's aspect ratios with `--aspect-beta` while keeping its volume fixed.
Simulated arrivals remain 0.25 m cubes.

```bash
bash experiments/distribution_shift/run.sh
```

The queue runs 18 evaluations. At $\beta=1$ it reuses the depth-three
search and seven-step rollout results from the box-order queues.
You can read the summary while the queue runs.

```bash
uv run python experiments/distribution_shift/summarize.py
```

The three gain columns compare each planner with the base policy
(`standalone`) in percentage points, pairing episodes by sequence.
An asterisk marks a reused result. Once all five rows show four fill
values and zero `full_list` terminations, regenerate the README figure.

```bash
uv run python experiments/distribution_shift/figure.py
```

The script writes `figures/binpack3d/distribution_shift/shape-shift.png`.

## Development

The [2D environment](../src/binpack2d/) is a separate grid reference.
All experiments above use [binpack3d](../src/binpack3d/).

```bash
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
uv run pyright
```
