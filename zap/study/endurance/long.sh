#!/bin/bash
# Run beyond the 8,192-block in-memory ledger and reopen in two new processes.
set -euo pipefail
cd "$(dirname "$0")/../../.."
dir=${1:-zap/study/results/endurance}
name=${2:-distance}
weights=${3:-"$dir/mixed.e10.npz"}
seed=${4:-6280197}
mkdir -p "$dir"
base=(bash zap/study/performance.sh -m zap.study.endurance.trial --weights "$weights" --out "$dir/$name" --state "$dir/$name-state" --days 660 --seed "$seed" --scale 2 --output 32768 --restore 30 --stop 6 --stop-limits 2 --pin --delayed --probe-all)
if [[ ${5:-} = locator ]];then base+=(--locator);fi
"${base[@]}" --until 90
[[ $(wc -l < "$dir/$name.jsonl") -eq 90 ]] || exit 1
"${base[@]}" --resume --until 600
[[ $(wc -l < "$dir/$name.jsonl") -eq 600 ]] || exit 1
"${base[@]}" --resume
[[ $(wc -l < "$dir/$name.jsonl") -eq 660 ]] || exit 1
