#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export INKLING_RUNTIME="${INKLING_RUNTIME:-$HOME/Library/Application Support/Zap}"
export INKLING_ZAP_TEST_CHECKPOINT="${INKLING_ZAP_TEST_CHECKPOINT:-$INKLING_RUNTIME/models/Inkling-2-Mini}"
export PYTHONPATH="$INKLING_RUNTIME/candidates/v0.8.6rc1/site:$PWD" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 VECLIB_MAXIMUM_THREADS=1
exec "$INKLING_RUNTIME/current/bin/python" -P -u "$@"
