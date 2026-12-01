#!/bin/bash
# E03(표시 상위 10개 문구의 참 비율) 실행(CPU, 몇 분). 결과: $OUT_DIR
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
E03="$(cd -- "$HERE/../e03" && pwd)"
PY="${PYTHON:-python3}"
: "${CUB_ROOT:?set CUB_ROOT to the CUB_200_2011 folder}"
: "${EZPC_ASSETS:?set EZPC_ASSETS to the EZPC assets folder (with cub_classes.txt)}"
: "${E01_OUTPUT_DIR:?set E01_OUTPUT_DIR to the E01_E02_E07 evaluate output folder}"
OUT_DIR="${OUT_DIR:-$PWD/outputs/e03}"
export CUB_ROOT EZPC_ASSETS E01_OUTPUT_DIR
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$OUT_DIR"
"$PY" -I "$E03/e03_truth_rate.py" "$E03/e03_rules.json" "$OUT_DIR/e03_truth_rate.json"
"$PY" -I "$E03/e03_image_score_list.py" "$E03/e03_rules.json" "$OUT_DIR/e03_image_score_list.json"
"$PY" -I "$E03/e03_within_species.py" "$E03/e03_rules.json" "$OUT_DIR/e03_within_species.json"
