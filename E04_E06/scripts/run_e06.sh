#!/usr/bin/env bash
# E06 part-color sentence discrimination and its controls.
#   order:     phrase-order control (AB vs BA, article and conjunction rewordings) + bootstrap analysis
#                                                                      -> $OUT_DIR/e06_order
#   binding:   main run, true sentence vs swapped-color / absent-color foils, template "a photo of {}"
#                                                                      -> $OUT_DIR/e06/summary.json, rows.csv
#   templates: the same comparison with two other text templates      -> $OUT_DIR/e06/summary_{noprefix,birdprefix}.json
#   sanity:    one-phrase color, color-only and class-name checks     -> $OUT_DIR/e06/sanity.json
#   crops:     single phrases scored on part crops (side = r x bbox diagonal, r = 0.35, 0.2, 0.5)
#                                                                      -> $OUT_DIR/e06/crops_r<r>.json
# Usage: scripts/run_e06.sh [order|binding|templates|sanity|crops|all]   (default: all)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
require_env EZPC_CODE
SRC="$HERE/../xai"
show_gpu

run_order() {
    "$PYTHON" "$SRC/e06_order.py" --out "$OUT_DIR/e06_order"
    "$PYTHON" "$SRC/e06_order_analysis.py" --res "$OUT_DIR/e06_order"
}

run_binding() {
    "$PYTHON" "$SRC/e06_binding.py" --out "$OUT_DIR/e06"
}

run_templates() {
    "$PYTHON" "$SRC/e06_binding.py" --template '{}' --tag _noprefix --out "$OUT_DIR/e06"
    "$PYTHON" "$SRC/e06_binding.py" --template 'a photo of a bird, {}.' --tag _birdprefix --out "$OUT_DIR/e06"
}

run_sanity() {
    "$PYTHON" "$SRC/e06_sanity.py" --out "$OUT_DIR/e06"
}

run_crops() {
    local r
    for r in 0.35 0.2 0.5; do
        "$PYTHON" "$SRC/e06_crops.py" --ratio "$r" --out "$OUT_DIR/e06"
    done
}

case "${1:-all}" in
    order) run_order ;;
    binding) run_binding ;;
    templates) run_templates ;;
    sanity) run_sanity ;;
    crops) run_crops ;;
    all) run_order; run_binding; run_templates; run_sanity; run_crops ;;
    *) echo "usage: $0 [order|binding|templates|sanity|crops|all]" >&2; exit 2 ;;
esac
echo "[$(date)] done"
