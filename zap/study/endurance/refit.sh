#!/bin/bash
# Train from scratch in an isolated directory, reusing complete activation shards.
set -euo pipefail
cd "$(dirname "$0")/../../.."
dir=${1:?Usage: bash zap/study/endurance/refit.sh output-folder [retain|cosine|smoke]}
kind=${2:-retain}
case "$kind" in
    smoke) count=2; epochs=1;;
    cosine|retain) count=5; epochs=18;;
    *) echo "Unknown recipe: $kind" >&2; exit 2;;
esac
mkdir -p "$dir"
if [[ -f "$dir/$kind.json" ]]; then
    echo "Fit exists. Use a different directory or move the previous $kind fit." >&2; exit 1
fi
native=(bash zap/study/performance.sh)
"${native[@]}" -m zap.study.endurance.recipe "$dir"
capture() {
    local folder=$1 seed=$2
    shift 2
    local i
    for ((i=0; i<count; i++)); do
        local base
        printf -v base '%s/%s/batch%03d' "$dir" "$folder" "$i"
        if [[ ! -f "$base.npz" || ! -f "$base.requests.npy" ]]; then
            "${native[@]}" -m zap.study.endurance.collect --out "$dir/$folder" --seed "$seed" --shards "$count" "$@"
            break
        fi
    done
}
capture features 993047
capture contrast 2170523 --contrast
options=(--lr .0012 --rank 96)
if [[ "$kind" != cosine ]]; then
    capture evidence 914577 --evidence
    options=(--lr .00085 --rank 192 --evidence "$count")
fi
"${native[@]}" -m zap.study.endurance.recipe "$dir" --check "$kind" --count "$count"
"${native[@]}" -m zap.study.endurance.train --features "$dir/features" --out "$dir/$kind" --batches "$count" --contrast "$count" --attention --cosine --epochs "$epochs" "${options[@]}"
