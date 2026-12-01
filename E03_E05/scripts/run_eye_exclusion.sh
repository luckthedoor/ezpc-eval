#!/bin/bash
# E05 눈 색 두 속성 제외 구간(CPU, 새 추론 없음). 입력: 전체 추출 묶음과 run_reanalysis.sh의 출력. 결과: $OUT_DIR/eye_exclusion/
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python3}"
: "${CUB_ROOT:?set CUB_ROOT to the CUB_200_2011 folder}"
: "${EZPC_ASSETS:?set EZPC_ASSETS to the EZPC assets folder}"
: "${E01_OUTPUT_DIR:?set E01_OUTPUT_DIR to the E01_E02_E07 evaluate output folder}"
OUT_DIR="${OUT_DIR:-$PWD/outputs/e05}"
REANALYSIS_JSON="${E05_REANALYSIS_JSON:-$OUT_DIR/reanalysis/e05_reanalysis_full.json}"
export CUB_ROOT EZPC_ASSETS E01_OUTPUT_DIR
export EZPC_WORK_DIR="${EZPC_WORK_DIR:-$OUT_DIR/work}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
mkdir -p "$OUT_DIR/eye_exclusion"
echo "stage=e05_eye_exclusion out=$OUT_DIR/eye_exclusion reference=$REANALYSIS_JSON"
"$PY" -B "$HERE/run_eye_exclusion.py" "$OUT_DIR/eye_exclusion" "$REANALYSIS_JSON" 2>&1 | tee "$OUT_DIR/eye_exclusion/run_eye_exclusion.log"
