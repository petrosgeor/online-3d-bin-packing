#!/usr/bin/env bash
# Evaluate certainty-equivalence box-order lookahead on the trained 2 m pallet
# value network and frozen placer (runs/binpack3d/pallet-2m-k10/m10, k = 10,
# m = 10, max_items = 240), one depth after another.
# Depths l = 1, 2, 3 (tag l<l>): each step plans over box sequences of length
# l with the mean item (0.25, 0.25, 0.25) filling newly revealed slots.
# 3 configurations in all.
#
# Run it inside tmux so it outlives the terminal:
#   tmux new-session -d -s binpack3d-lookahead-ablation -n eval scripts/binpack3d/experiments/run_lookahead_ablation.sh
#
# Configuration <tag> writes runs/binpack3d/lookahead-pallet-2m-k10-m10/<tag>/result.json.
# Its output goes to <tag>.log next to the folder while it runs, and then moves
# into the folder as eval.log. A configuration whose folder exists is skipped.
# A configuration that fails does not stop the queue; every exit code is
# printed at the end.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 1

RUN_DIR="runs/binpack3d/pallet-2m-k10/m10"
EXPERIMENT="lookahead-pallet-2m-k10-m10"
DEPTHS=(1 2 3)
tags=()
declare -A exit_code

# Evaluate one configuration: run_config <tag> <eval_lookahead.py flags...>
run_config() {
  local tag=$1
  shift
  tags+=("${tag}")
  local out="runs/binpack3d/${EXPERIMENT}/${tag}"
  local log="${out}.log"
  # Never touch a finished configuration: skip it if its folder exists.
  if [ -e "${out}" ]; then
    echo "=== Skipping ${tag}: ${out} already exists ==="
    exit_code[${tag}]="skipped"
    return
  fi
  echo "=== Starting ${tag} ($(date)) ==="
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    uv run python scripts/binpack3d/eval_lookahead.py \
    --run-dir "${RUN_DIR}" --out-dir "${out}" "$@" 2>&1 | tee "${log}"
  exit_code[${tag}]=${PIPESTATUS[0]}
  # The folder exists only if eval_lookahead.py finished; otherwise the log
  # stays next to it.
  if [ -d "${out}" ]; then
    mv "${log}" "${out}/eval.log"
  fi
  echo "=== Finished ${tag} (exit ${exit_code[${tag}]}, $(date)) ==="
}

mkdir -p "runs/binpack3d/${EXPERIMENT}"
for d in "${DEPTHS[@]}"; do
  run_config "l${d}" --depth "${d}"
done

echo "=== All configurations finished ($(date)) ==="
for tag in "${tags[@]}"; do
  echo "  ${EXPERIMENT}/${tag}: exit ${exit_code[${tag}]}"
done

# Keep the tmux window open so the output can still be read.
exec bash
