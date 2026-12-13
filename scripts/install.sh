#!/bin/bash
# Create a dedicated oMLX environment. Never patch a user's existing Python.
set -euo pipefail
umask 077
if [[ "$(uname -sm)" != "Darwin arm64" || $(sw_vers -productVersion | cut -d. -f1) -lt 15 ]]; then
    echo "This oMLX wheel requires Apple Silicon and macOS 15 or newer." >&2
    exit 1
fi
for tool in uv git curl; do command -v "$tool" >/dev/null || { echo "Missing $tool" >&2; exit 1; }; done
export INKLING_RUNTIME="${INKLING_RUNTIME:-$HOME/Library/Application Support/Zap}"
[[ "$INKLING_RUNTIME" = /* ]] || { echo "Use an absolute INKLING_RUNTIME" >&2; exit 1; }
root="$(cd "$(dirname "$0")/.." && pwd -P)"
cd "$root"
mkdir -p "$INKLING_RUNTIME"
cd "$INKLING_RUNTIME"
if [[ ! -f .zap-runtime-v1 ]]; then
    if [[ -n "$(ls -A)" ]]; then echo "Choose an empty runtime folder. Refusing to modify $PWD" >&2; exit 1; fi
    touch .zap-runtime-v1
fi
if [[ ! -x current/bin/python ]]; then uv venv --python 3.12.15 current; fi
wheel=omlx-0.8.6rc1-cp312-cp312-macosx_15_0_universal2.whl
if [[ ! -f "$wheel" ]]; then
    curl -fL --retry 3 "https://github.com/jundot/omlx/releases/download/v0.8.6rc1/$wheel" -o "$wheel.part"
    mv "$wheel.part" "$wheel"
fi
echo "66e552166c580a620cd668f3a65a7cb305c684cd8413cf2b55fb17fee599044f  $wheel" | shasum -a 256 -c -
uv pip install --python current/bin/python -c "$root/scripts/constraints.txt" "$wheel"
cd "$root"
"$INKLING_RUNTIME/current/bin/python" -I scripts/setup_runtime.py "$@"
bash zap/study/performance.sh -c 'from zap.service import release_files; from zap.study.recovery.runner import RUNTIME; release_files(RUNTIME); print("Zap runtime ready at", RUNTIME)'
