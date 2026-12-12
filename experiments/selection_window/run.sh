#!/usr/bin/env bash
# Train three 3D value networks one after another: lookahead k = 6 and
# selection window m = 1, 2, 3, 400 rounds each.
#
# Run it inside tmux so it outlives the terminal:
#   tmux new-session -d -s binpack3d-m-ablation -n train experiments/selection_window/run.sh
#
# Run m writes runs/binpack3d/m-ablation-k6/m<m>/. Its output goes to
# m<m>.log next to the run while it trains, and then moves into the run as
# train.log. A run whose folder exists is skipped. A run that fails does not
# stop the queue; every run's exit code is printed at the end.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1

LOOKAHEAD=6
ROUNDS=400
EXPERIMENT="m-ablation-k${LOOKAHEAD}"
SELECTION_WINDOWS=(1 2 3)
declare -A exit_code

mkdir -p "runs/binpack3d/${EXPERIMENT}"
for m in "${SELECTION_WINDOWS[@]}"; do
  name="${EXPERIMENT}/m${m}"
  log="runs/binpack3d/${name}.log"
  # Never touch a finished run: skip it if its folder exists.
  if [ -e "runs/binpack3d/${name}" ]; then
    echo "=== Skipping ${name}: runs/binpack3d/${name} already exists ==="
    exit_code[${m}]="skipped"
    continue
  fi
  echo "=== Starting ${name} ($(date)) ==="
  uv run python scripts/binpack3d/training/train_value.py \
    --run-name "${name}" --lookahead "${LOOKAHEAD}" --selection-window "${m}" \
    --rounds "${ROUNDS}" 2>&1 | tee "${log}"
  exit_code[${m}]=${PIPESTATUS[0]}
  # The run folder exists only if train_value.py got as far as making it;
  # otherwise the log stays next to it.
  if [ -d "runs/binpack3d/${name}" ]; then
    mv "${log}" "runs/binpack3d/${name}/train.log"
  fi
  echo "=== Finished ${name} (exit ${exit_code[${m}]}, $(date)) ==="
done

echo "=== All runs finished ($(date)) ==="
for m in "${SELECTION_WINDOWS[@]}"; do
  echo "  ${EXPERIMENT}/m${m}: exit ${exit_code[${m}]}"
done

# Keep the tmux window open so the output can still be read.
exec bash
