#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
dir=${1:-zap/study/results/endurance}
if [[ -e "$dir/reference.json" ]];then
    echo "A reference fit already exists here." >&2; exit 2
fi
run=(bash zap/study/performance.sh)
test -f "$dir/tuned.e10.npz"
for id in 000 001 002 003;do
    if [[ ! -f "$dir/pin/batch$id.npz" || ! -f "$dir/pin/batch$id.requests.npy" ]];then
        "${run[@]}" -m zap.study.endurance.collect --pin --out "$dir/pin" --seed 619201 --shards 4
        break
    fi
done
"${run[@]}" -m zap.study.endurance.recipe "$dir" --check reference
"${run[@]}" -m zap.study.endurance.tune --pin --root "$dir" --weights "$dir/tuned.e10.npz" --rank 48 --lr .002 --epochs 10 --out "$dir/reference"
