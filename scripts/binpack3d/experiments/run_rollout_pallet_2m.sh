#!/usr/bin/env bash
# Evaluate certainty-equivalence rollout planning on the trained 2 m pallet
# value network (runs/binpack3d/pallet-2m-k6/m1, k = 6, m = 1, max_items = 240),
# one configuration after another.
# Depth H = 0 is the one-step greedy policy. For each depth H = 1..4, every
# imagined arrival is the mean item (0.25, 0.25, 0.25) (certainty equivalence,
# tag d<H>-ce). Only the 8 best root candidates by one-step score are rolled
# out; inside the rollout the greedy base policy scores every candidate.
# 5 configurations in all.
#
# Run it inside tmux so it outlives the terminal:
#   tmux new-session -d -s binpack3d-rollout-pallet-2m -n eval scripts/binpack3d/experiments/run_rollout_pallet_2m.sh
#
# Configuration <tag> writes runs/binpack3d/rollout-pallet-2m-k6-m1/<tag>/result.json.
# Its output goes to <tag>.log next to the folder while it runs, and then moves
# into the folder as eval.log. A configuration whose folder exists is skipped.
# A configuration that fails does not stop the queue; every exit code is
# printed at the end.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 1

RUN_DIR="runs/binpack3d/pallet-2m-k6/m1"
EXPERIMENT="rollout-pallet-2m-k6-m1"
TOP_K=8
DEPTHS=(1 2 3 4)
tags=()
declare -A exit_code

# Evaluate one configuration: run_config <tag> <eval_rollout.py flags...>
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
  uv run python scripts/binpack3d/eval_rollout.py \
    --run-dir "${RUN_DIR}" --out-dir "${out}" "$@" 2>&1 | tee "${log}"
  exit_code[${tag}]=${PIPESTATUS[0]}
  # The folder exists only if eval_rollout.py finished; otherwise the log
  # stays next to it.
  if [ -d "${out}" ]; then
    mv "${log}" "${out}/eval.log"
  fi
  echo "=== Finished ${tag} (exit ${exit_code[${tag}]}, $(date)) ==="
}

mkdir -p "runs/binpack3d/${EXPERIMENT}"
run_config d0 --depth 0
for d in "${DEPTHS[@]}"; do
  run_config "d${d}-ce" --depth "${d}" --certainty-equivalent --samples 1 \
    --top-k "${TOP_K}"
done

echo "=== All configurations finished ($(date)) ==="
for tag in "${tags[@]}"; do
  echo "  ${EXPERIMENT}/${tag}: exit ${exit_code[${tag}]}"
done

# Keep the tmux window open so the output can still be read.
exec bash
