#!/usr/bin/env bash
# Figures and markdown tables for E04 and E06 from the result folders under $OUT_DIR (CPU only).
#   -> $OUT_DIR/figures
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
"$PYTHON" "$HERE/../xai/figures.py" --res "$OUT_DIR" --out "$OUT_DIR/figures"
