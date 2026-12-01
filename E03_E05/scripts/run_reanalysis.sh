#!/bin/bash
# E05 문구별 재분석(CPU, 새 추론 없음). run_e05.sh의 전체 추출 묶음을 읽음. 결과: $OUT_DIR/reanalysis/
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python3}"
: "${CUB_ROOT:?set CUB_ROOT to the CUB_200_2011 folder}"
: "${EZPC_ASSETS:?set EZPC_ASSETS to the EZPC assets folder}"
: "${E01_OUTPUT_DIR:?set E01_OUTPUT_DIR to the E01_E02_E07 evaluate output folder}"
OUT_DIR="${OUT_DIR:-$PWD/outputs/e05}"
export CUB_ROOT EZPC_ASSETS E01_OUTPUT_DIR
export EZPC_WORK_DIR="${EZPC_WORK_DIR:-$OUT_DIR/work}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
mkdir -p "$OUT_DIR/reanalysis"
echo "stage=e05_reanalysis out=$OUT_DIR/reanalysis"
"$PY" -B "$HERE/run_reanalysis.py" "$OUT_DIR/reanalysis" 2>&1 | tee "$OUT_DIR/reanalysis/run_reanalysis.log"
