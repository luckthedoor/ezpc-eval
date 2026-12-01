#!/bin/bash
# E05(부위 가림) 본 실행(GPU 1개): 64장 시험 추출 → 전체 추출 → 사진별 재현 기록 → 분석·판정. 결과: $OUT_DIR
# prep_data.sh를 같은 OUT_DIR / EZPC_WORK_DIR로 먼저 실행해 둘 것.
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python3}"
: "${CUB_ROOT:?set CUB_ROOT to the CUB_200_2011 folder}"
: "${EZPC_ASSETS:?set EZPC_ASSETS to the EZPC assets folder}"
: "${E01_OUTPUT_DIR:?set E01_OUTPUT_DIR to the E01_E02_E07 evaluate output folder}"
OUT_DIR="${OUT_DIR:-$PWD/outputs/e05}"
export CUB_ROOT EZPC_ASSETS E01_OUTPUT_DIR
export EZPC_WORK_DIR="${EZPC_WORK_DIR:-$OUT_DIR/work}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$OUT_DIR"
echo "stage=e05_run out=$OUT_DIR work=$EZPC_WORK_DIR gpu=${CUDA_VISIBLE_DEVICES:-default}"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
"$PY" -B "$HERE/run_e05.py" "$OUT_DIR" 2>&1 | tee "$OUT_DIR/run_e05.log"
