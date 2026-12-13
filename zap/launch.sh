#!/bin/bash
set -euo pipefail
root="$(cd -- "$(dirname -- "$0")/.." && pwd -P)"
export INKLING_RUNTIME="${INKLING_RUNTIME:-$HOME/Library/Application Support/Zap}"
exec bash "$root/zap/study/performance.sh" -m zap.service --runtime "$INKLING_RUNTIME" "$@"
