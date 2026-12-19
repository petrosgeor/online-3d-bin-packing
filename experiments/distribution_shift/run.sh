#!/usr/bin/env bash
# Run after the box-order search and rollout queues, one evaluation at a time.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run_dir=runs/binpack3d/pallet-2m-k10/m10
selector=runs/binpack3d/selector/pallet-2m-k10-m10/network.pt
experiment=runs/binpack3d/distribution-shift-pallet-2m-k10-m10
summary=()

run_config() {
    local beta=$1 tag=$2
    shift 2
    local dir="$experiment/beta-$beta"
    local out="$dir/$tag" log="$dir/$tag.log"
    if [[ -f "$out/result.json" ]]; then
        summary+=("$beta $tag skipped (complete)")
        return
    fi

    mkdir -p "$dir" || exit 1
    uv run python -u scripts/binpack3d/evaluation/eval_lookahead.py \
        --run-dir "$run_dir" --out-dir "$out" --aspect-beta "$beta" \
        --log-every 20 "$@" 2>&1 | tee -a "$log"
    local status=$?
    if [[ $status == 0 ]]; then
        mv "$log" "$out/eval.log" || status=1
    fi
    summary+=("$beta $tag exit $status")
}

for beta in 0.00 0.50 1.00 1.50 1.75; do
    run_config "$beta" standalone --standalone --selector "$selector"
    run_config "$beta" l1-h0 --depth 1
done

# At beta=1 the original box-order experiments supply these two results.
for beta in 0.50 1.50 0.00 1.75; do
    run_config "$beta" l1-h7 --depth 1 --rollout-horizon 7 --selector "$selector"
    run_config "$beta" l3-h0 --depth 3
done

printf '%s\n' "${summary[@]}"
uv run python experiments/distribution_shift/summarize.py
exec bash
