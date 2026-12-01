#!/usr/bin/env bash
# Auxiliary: evaluate the public checkpoint (A) and its initial value (Phi) with the EZPC repository's own
# test.py on CUB-200-2011 / RN50. No training. Used to confirm the starting point before E04 and E06.
#   -> $OUT_DIR/eval_ckpt/{A,Phi}/CUB-200-2011_RN50_results.txt
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
require_env EZPC_CODE
EZPC_CODE="$(to_abs "$EZPC_CODE")"
DATA="$(to_abs "${EZPC_ASSETS:-$EZPC_CODE/data}")"
CKPT="$(to_abs "${EZPC_CKPT:-$EZPC_CODE/checkpoints/CUB-200-2011_backbone_RN50_weight_5.0_epoch_10000_lr_0.01_bs_1000000/best_A.pth}")"
OUT="$(to_abs "$OUT_DIR")/eval_ckpt"
show_gpu

cd "$EZPC_CODE"
"$PYTHON" test.py --dataset CUB-200-2011 --dataset_root "$DATA" --backbone RN50 \
    --checkpoint_path "$CKPT" --output_path "$OUT/A"
"$PYTHON" test.py --dataset CUB-200-2011 --dataset_root "$DATA" --backbone RN50 \
    --use_concept_matrix --output_path "$OUT/Phi"

for d in A Phi; do echo "== $d"; cat "$OUT/$d/CUB-200-2011_RN50_results.txt"; done
echo "[$(date)] done"
