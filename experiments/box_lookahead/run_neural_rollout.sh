#!/usr/bin/env bash
# Run in a host tmux session. The H=0 references already exist in the
# box-order search experiment. Use the same value run and evaluation set.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1

run_dir=runs/binpack3d/pallet-2m-k10/m10
selector=runs/binpack3d/selector/pallet-2m-k10-m10/network.pt
experiment=runs/binpack3d/neural-rollout-pallet-2m-k10-m10
mkdir -p "$experiment" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
summary=()

run_config() {
    local depth=$1 horizon=$2 tag="l$1-h$2"
    local out="$experiment/$tag" log="$experiment/$tag.log"
    if [[ -f "$out/result.json" ]]; then
        summary+=("$tag skipped (complete)")
        return
    fi

    echo "=== Starting $tag ($(date)) ==="
    uv run python scripts/binpack3d/evaluation/eval_lookahead.py \
        --run-dir "$run_dir" --selector "$selector" \
        --depth "$depth" --rollout-horizon "$horizon" \
        --out-dir "$out" 2>&1 | tee -a "$log"
    local status=$?
    if [[ $status == 0 ]]; then
        mv "$log" "$out/eval.log" || status=1
    fi
    summary+=("$tag exit $status")
}

for horizon in {1..9}; do
    run_config 1 "$horizon"
done
run_config 2 1

echo "=== Neural rollout queue finished ($(date)) ==="
printf '  %s\n' "${summary[@]}"
exec bash
