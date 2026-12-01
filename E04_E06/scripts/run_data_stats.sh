#!/usr/bin/env bash
# Auxiliary: data counts behind E04/E06 and the E04 text-query map check (needs a CUDA GPU)  -> $OUT_DIR/data_stats.json
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
require_env EZPC_CODE
show_gpu
"$PYTHON" "$HERE/../xai/data_stats.py" --out "$OUT_DIR/data_stats.json"
echo "[$(date)] done"
