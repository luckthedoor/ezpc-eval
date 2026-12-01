#!/bin/bash
# E05 데이터 준비(CPU, GPU 없음): CUB_200_2011 확인(없으면 공식 배포본을 받아 풂), 사진 목록 해시와 입력 해시 기록.
# 결과: $OUT_DIR/data_manifest.json, $EZPC_WORK_DIR/data_manifest.json, $EZPC_WORK_DIR/file_list.tsv
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python3}"
: "${CUB_ROOT:?set CUB_ROOT to the CUB_200_2011 folder (downloaded and extracted there if missing)}"
: "${EZPC_ASSETS:?set EZPC_ASSETS to the EZPC assets folder}"
: "${E01_OUTPUT_DIR:?set E01_OUTPUT_DIR to the E01_E02_E07 evaluate output folder}"
OUT_DIR="${OUT_DIR:-$PWD/outputs/e05}"
export CUB_ROOT EZPC_ASSETS E01_OUTPUT_DIR
export EZPC_WORK_DIR="${EZPC_WORK_DIR:-$OUT_DIR/work}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$OUT_DIR"
echo "stage=e05_prep_data out=$OUT_DIR work=$EZPC_WORK_DIR"
"$PY" -B "$HERE/prep_data.py" "$OUT_DIR" 2>&1 | tee "$OUT_DIR/prep_data.log"
