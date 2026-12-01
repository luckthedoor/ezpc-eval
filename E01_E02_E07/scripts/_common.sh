#!/bin/bash
# Shared setup for the launchers in scripts/. Sourced, not run directly.
set -euo pipefail
EZPC_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$EZPC_ROOT"
if [[ ! -f config/runtime.env || ! -f config/runtime.json ]]; then
    echo 'Missing runtime files. Create config/runtime.json and config/runtime.env with tools/prepare_runtime.py first.' >&2
    exit 2
fi
# Generated configuration may come from Windows. Normalize line endings before
# sourcing so a trailing CR cannot become part of the executable path.
source <(tr -d '\r' < config/runtime.env)
: "${EZPC_PYTHON:?Set the project Python absolute path}"
if [[ "$EZPC_PYTHON" != /* || ! -x "$EZPC_PYTHON" ]]; then
    echo 'EZPC_PYTHON must be an executable absolute path.' >&2
    exit 2
fi
export PYTHONPATH="$EZPC_ROOT/src"
OMP_NUM_THREADS="$("$EZPC_PYTHON" -c 'import json; v=json.load(open("config/runtime.json"))["threads"]; assert type(v) is int and v > 0, "threads must be a positive integer"; print(v)')"
export OMP_NUM_THREADS
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p outputs
printf 'stage=%s\n' "$EZPC_STAGE"
