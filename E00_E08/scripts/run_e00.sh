#!/usr/bin/env bash
# E00: prediction preservation. Top-1 agreement and accuracy of CLIP (v_x t_k^T), EZPC (v_x A A^T t_k^T)
# and A = Phi^T on the CUB-200-2011 test images, using the public EZPC RN50 embeddings and the public
# lambda=5 checkpoint. Unless SKIP_EXTRACT=1, it also re-extracts CLIP RN50 image embeddings from the
# original CUB images (written to $OUT_DIR/E00/ours_RN50_embeddings.pt, used later by E08).
#
# Environment variables
#   EZPC_ASSETS  (required) folder that contains CUB-200-2011/embeddings/ from the public EZPC embedding release
#   CUB_ROOT     (required) the CUB_200_2011 folder (images.txt, image_class_labels.txt,
#                train_test_split.txt, images/)
#   EZPC_CKPT    public lambda=5 checkpoint best_A.pth
#                (default: $EZPC_ASSETS/checkpoints/CUB-200-2011_backbone_RN50_weight_5.0_epoch_10000_lr_0.01_bs_1000000/best_A.pth)
#   OUT_DIR      results root, E00 writes to $OUT_DIR/E00 (default: <this folder>/results)
#   PYTHON       python interpreter (default: python)
#   DEVICE       torch device for re-extraction (default: cuda; falls back to cpu if CUDA is unavailable)
#   CLIP_CACHE   folder holding CLIP RN50.pt (optional; default: the CLIP package's own cache)
#   NUM_WORKERS  DataLoader workers for re-extraction (default: 8)
#   SKIP_EXTRACT set to 1 to evaluate only the public embeddings (no images, no CLIP needed)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$HERE")"

: "${EZPC_ASSETS:?set EZPC_ASSETS to the folder that contains CUB-200-2011/embeddings/}"
: "${CUB_ROOT:?set CUB_ROOT to the CUB_200_2011 folder}"
EZPC_CKPT="${EZPC_CKPT:-$EZPC_ASSETS/checkpoints/CUB-200-2011_backbone_RN50_weight_5.0_epoch_10000_lr_0.01_bs_1000000/best_A.pth}"
OUT_DIR="${OUT_DIR:-$REPO/results}"
PYTHON="${PYTHON:-python}"
DEVICE="${DEVICE:-cuda}"
CLIP_CACHE="${CLIP_CACHE:-}"
NUM_WORKERS="${NUM_WORKERS:-8}"
SKIP_EXTRACT="${SKIP_EXTRACT:-0}"
OUT="$OUT_DIR/E00"

# ---- inputs ----
EMB_DIR="$EZPC_ASSETS/CUB-200-2011/embeddings"
missing=0
for f in RN50_classname_embs.pt RN50_concept_matrix.pt RN50_test_embeddings.pt test_ids.pt \
         splits/class_split.pt splits/RN50_seen_test_embs.pt splits/RN50_unseen_test_embs.pt \
         splits/seen_test_ids.pt; do
  if [ ! -s "$EMB_DIR/$f" ]; then echo "ERROR: missing $EMB_DIR/$f" >&2; missing=1; fi
done
[ -s "$EZPC_CKPT" ] || { echo "ERROR: missing checkpoint $EZPC_CKPT (set EZPC_CKPT)" >&2; missing=1; }
for f in images.txt image_class_labels.txt train_test_split.txt; do
  [ -s "$CUB_ROOT/$f" ] || { echo "ERROR: missing $CUB_ROOT/$f" >&2; missing=1; }
done
[ "$missing" = "0" ] || exit 1

mkdir -p "$OUT"

# ---- environment report (the reported run used torch 2.2.0) ----
"$PYTHON" - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
if not torch.__version__.startswith("2.2.0"):
    print(f"WARNING: torch {torch.__version__} differs from the version used for the reported run (2.2.0)")
PY

EXTRA_ARGS=()
if [ "$SKIP_EXTRACT" = "1" ]; then
  EXTRA_ARGS+=(--skip_extract)
else
  "$PYTHON" -c "import clip" || { echo "ERROR: the OpenAI CLIP package (import clip) is required unless SKIP_EXTRACT=1" >&2; exit 1; }
  [ -d "$CUB_ROOT/images" ] || { echo "ERROR: missing $CUB_ROOT/images" >&2; exit 1; }
fi
if [ -n "$CLIP_CACHE" ]; then
  EXTRA_ARGS+=(--clip_cache "$CLIP_CACHE")
fi

"$PYTHON" "$REPO/code/e00_agreement.py" \
    --cub_root "$CUB_ROOT" \
    --official_root "$EZPC_ASSETS" \
    --checkpoint "$EZPC_CKPT" \
    --config_dir "$REPO/configs" \
    --out_dir "$OUT" \
    --device "$DEVICE" \
    --batch_size 256 \
    --num_workers "$NUM_WORKERS" \
    --n_boot 2000 \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}

echo "E00 results: $OUT"
