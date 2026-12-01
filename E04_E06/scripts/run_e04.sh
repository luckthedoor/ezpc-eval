#!/usr/bin/env bash
# E04 explanation-map localization.
#   224: main run, 224x224 input (7x7 map), saves 4 heatmap examples per part   -> $OUT_DIR/e04
#   448: resolution check, 448x448 input (14x14 map), same rows and scoring     -> $OUT_DIR/e04_448
# Usage: scripts/run_e04.sh [224|448|all]   (default: all)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
require_env EZPC_CODE
SRC="$HERE/../xai"
show_gpu

run_224() {
    rm -rf -- "$OUT_DIR/e04/examples"
    "$PYTHON" "$SRC/e04_localize.py" --examples 4 --out "$OUT_DIR/e04"
}

run_448() {
    rm -rf -- "$OUT_DIR/e04_448/examples"
    "$PYTHON" "$SRC/e04_localize.py" --size 448 --batch 32 --examples 4 --out "$OUT_DIR/e04_448"
}

case "${1:-all}" in
    224) run_224 ;;
    448) run_448 ;;
    all) run_224; run_448 ;;
    *) echo "usage: $0 [224|448|all]" >&2; exit 2 ;;
esac
echo "[$(date)] done"
