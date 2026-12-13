#!/bin/bash
# Follow-up controls for the selected adapter.
set -euo pipefail
cd "$(dirname "$0")/../../.."
dir=${1:-zap/study/results/endurance}
weights=${2:-"$dir/mixed.e10.npz"}
mkdir -p "$dir"
run=(bash zap/study/performance.sh)
"${run[@]}" -m zap.study.endurance.trial --weights "$weights" --out "$dir/continuous" --days 32 --seed 6280197 --scale 2 --output 32768 --restore 0 --stop 6 --stop-limits 2 --pin --locator --delayed --probe-all
"${run[@]}" -m zap.study.endurance.verify "$dir/continuous"
"${run[@]}" -m zap.study.endurance.paper --weights "$weights" --out "$dir/mixednews" --seed 99163 --days 24 --pin --locator
"${run[@]}" -m zap.study.endurance.configs --weights "$weights" --out "$dir/mixededits"
