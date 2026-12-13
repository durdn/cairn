#!/bin/bash
# One complete refit. Use a fresh folder or the extracted feature cache.
set -euo pipefail
cd "$(dirname "$0")/../../.."
dir=${1:?Usage: bash zap/study/endurance/train_release.sh output-directory}
for name in retain tuned reference mixed;do
    if [[ -e "$dir/$name.json" ]];then
        echo "Training output exists at $dir/$name.json. Choose a fresh folder." >&2
        exit 1
    fi
done
bash zap/study/endurance/refit.sh "$dir" retain
tune=(bash zap/study/performance.sh -m zap.study.endurance.tune --root "$dir")
"${tune[@]}" --weights "$dir/retain.e18.npz" --out "$dir/tuned"
bash zap/study/endurance/pin.sh "$dir"
"${tune[@]}" --pin --rehearse --weights "$dir/tuned.e10.npz" --rank 48 --lr .002 --epochs 10 --out "$dir/mixed"
shasum -a 256 "$dir/mixed.e10.npz"
