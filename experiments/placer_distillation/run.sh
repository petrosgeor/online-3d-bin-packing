#!/usr/bin/env bash
# Distill the k = 10, m = 1 value teacher on the 2 m pallet.
# Prerequisite (from the repository root):
#   uv run python scripts/binpack3d/training/train_value.py --run-name pallet-2m-k10/m1 \
#     --lookahead 10 --selection-window 1 --rounds 400 --bin-height 2.0 --max-items 240
# Run in tmux:
#   tmux new-session -d -s binpack3d-placer experiments/placer_distillation/run.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

teacher="runs/binpack3d/pallet-2m-k10/m1"
name="pallet-2m-k10-m1"
data="runs/binpack3d/policy-data/$name"
run="runs/binpack3d/placer/$name"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if [[ -e "$run" ]]; then
  echo "Skipping existing run $run"
  exec bash
fi

if [[ ! -e "$data" ]]; then
  uv run python scripts/binpack3d/collection/collect_placer_data.py \
    --run-dir "$teacher" --checkpoint network.pt --out-name "$name" \
    --bins 64 --train-steps-per-bin 6250 --val-steps-per-bin 313 \
    --epsilon 0.1 --train-seed 10000 --val-seed 20000
fi

mkdir -p "$(dirname "$run")"
uv run python scripts/binpack3d/training/train_placer.py \
  --data-dir "$data" --run-name "placer/$name" \
  --epochs 30 --batch-size 256 --temperature 0.003 --seed 0 2>&1 | tee "$run.log"
mv "$run.log" "$run/train.log"
exec bash
