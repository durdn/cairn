#!/bin/bash
# Cut the native process halfway through, then resume the exact agent and KV.
set -euo pipefail
cd "$(dirname "$0")/../../.."
folder=${1:-zap/study/results/endurance}
name=${2:-marathon}
weights=${3:-"$folder/cosine.e18.npz"}
state=${4:-"$folder/$name-state"}
seed=${5:-785343}
days=${6:-180}
cut=${7:-90}
scale=${8:-2}
target=${9:-low}
if ((cut < 30 || cut >= days || cut % 30 != 0)); then
    echo "Cut must be a 30-day checkpoint before the end." >&2
    exit 2
fi
mkdir -p "$folder"
args=(-m zap.study.endurance.trial --weights "$weights" --out "$folder/$name" --state "$state" --days "$days" --target "$target" --seed "$seed" --scale "$scale" --output 32768 --restore 30 --stop 6 --delayed)
if [[ ${10:-} = pin ]];then args+=(--pin);fi
bash zap/study/performance.sh "${args[@]}" --until "$cut"
if [[ $(wc -l < "$folder/$name.jsonl") -eq "$cut" ]]; then
    bash zap/study/performance.sh "${args[@]}" --resume
fi
