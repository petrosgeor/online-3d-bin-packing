#!/usr/bin/env bash
# Train three 3D value networks one after another: lookahead k = 6 and
# selection window m = 1, 2, 3, 25 rounds each.
#
# Run it inside tmux so it outlives the terminal:
#   tmux new-session -d -s binpack3d-m-ablation -n train scripts/binpack3d/run_m_ablation.sh
#
# Run m writes runs/3d-k6-m<m>/ and the log runs/3d-k6-m<m>.log. A run that
# fails does not stop the queue; every run's exit code is printed at the end.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
mkdir -p runs

LOOKAHEAD=6
ROUNDS=25
SELECTION_WINDOWS=(1 2 3)
declare -A exit_code

for m in "${SELECTION_WINDOWS[@]}"; do
  name="3d-k${LOOKAHEAD}-m${m}"
  echo "=== Starting ${name} ($(date)) ==="
  uv run python scripts/binpack3d/train.py \
    --run-name "${name}" --lookahead "${LOOKAHEAD}" --selection-window "${m}" \
    --rounds "${ROUNDS}" 2>&1 | tee "runs/${name}.log"
  exit_code[${m}]=${PIPESTATUS[0]}
  echo "=== Finished ${name} (exit ${exit_code[${m}]}, $(date)) ==="
done

echo "=== All runs finished ($(date)) ==="
for m in "${SELECTION_WINDOWS[@]}"; do
  echo "  3d-k${LOOKAHEAD}-m${m}: exit ${exit_code[${m}]}"
done

# Keep the tmux window open so the output can still be read.
exec bash
