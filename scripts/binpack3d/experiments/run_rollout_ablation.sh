#!/usr/bin/env bash
# Evaluate rollout planning on the trained k = 6, m = 1 value network
# (runs/binpack3d/m-ablation-k6/m1), one configuration after another.
# Depth H = 0 is the one-step greedy policy. For each depth H = 1..4, the
# imagined arrivals are either the mean item (certainty equivalence, tag
# d<H>-ce) or M = 1, 2, 4, 8 sampled sequences (tag d<H>-m<M>). Only the 8 best
# root candidates by one-step score are rolled out; inside the rollout the
# greedy base policy scores every candidate. 21 configurations in all.
#
# Run it inside tmux so it outlives the terminal:
#   tmux new-session -d -s binpack3d-rollout-ablation -n eval scripts/binpack3d/experiments/run_rollout_ablation.sh
#
# Configuration <tag> writes runs/binpack3d/rollout-ablation-k6-m1/<tag>/result.json.
# Its output goes to <tag>.log next to the folder while it runs, and then moves
# into the folder as eval.log. A configuration whose folder exists is skipped.
# A configuration that fails does not stop the queue; every exit code is
# printed at the end.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 1

RUN_DIR="runs/binpack3d/m-ablation-k6/m1"
EXPERIMENT="rollout-ablation-k6-m1"
TOP_K=8
DEPTHS=(1 2 3 4)
MC_SAMPLES=(1 2 4 8)
ROLLOUT_SEED=0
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
  for m in "${MC_SAMPLES[@]}"; do
    run_config "d${d}-m${m}" --depth "${d}" --samples "${m}" \
      --top-k "${TOP_K}" --rollout-seed "${ROLLOUT_SEED}"
  done
done

echo "=== All configurations finished ($(date)) ==="
for tag in "${tags[@]}"; do
  echo "  ${EXPERIMENT}/${tag}: exit ${exit_code[${tag}]}"
done

# Keep the tmux window open so the output can still be read.
exec bash
