#!/usr/bin/env bash
# E08: lambda sweep. Retrains the EZPC concept matrix A from A = Phi^T on the public seen-species training
# embeddings for each lambda in {0, 0.01, 0.1, 1, 5, 10, 100, 1000} (10000 epochs, Adam lr 0.01, full batch,
# column renormalisation after every step, seed 1234), then measures CLIP agreement / accuracy and
# concept-attribute AUROC for every trained A, for A = Phi^T and for the public lambda=5 checkpoint.
#
# Environment variables
#   EZPC_ASSETS  (required) folder that contains CUB-200-2011/embeddings/ from the public EZPC embedding release
#   CUB_ROOT     (required) the CUB_200_2011 folder (images.txt, image_class_labels.txt, train_test_split.txt,
#                attributes/image_attribute_labels.txt); attributes.txt may sit in CUB_ROOT/attributes/,
#                in CUB_ROOT or in its parent folder (where the official archive puts it)
#   EZPC_CKPT    public lambda=5 checkpoint best_A.pth
#                (default: $EZPC_ASSETS/checkpoints/CUB-200-2011_backbone_RN50_weight_5.0_epoch_10000_lr_0.01_bs_1000000/best_A.pth)
#   OUT_DIR      results root, E08 writes to $OUT_DIR/E08 ($OUT_DIR/E08_smoke in smoke mode)
#                (default: <this folder>/results)
#   OURS_EMBS    E00 re-extracted embeddings, used only for the linear-probe baseline
#                (default: $OUT_DIR/E00/ours_RN50_embeddings.pt)
#   PYTHON       python interpreter (default: python)
#   DEVICE       torch device (default: cuda; falls back to cpu if CUDA is unavailable)
#   E08_SMOKE    set to 1 for a smoke test: lambda 0 and 5 only, 100 epochs, 200 bootstrap samples,
#                200 probe steps
#   E08_ARGS     extra arguments passed to e08_lambda_sweep.py, e.g.
#                E08_ARGS="--reuse_ckpt_dir <previous E08 out>/ckpt --attr_map <edited concept_attr_map.csv>"
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$HERE")"

: "${EZPC_ASSETS:?set EZPC_ASSETS to the folder that contains CUB-200-2011/embeddings/}"
: "${CUB_ROOT:?set CUB_ROOT to the CUB_200_2011 folder}"
EZPC_CKPT="${EZPC_CKPT:-$EZPC_ASSETS/checkpoints/CUB-200-2011_backbone_RN50_weight_5.0_epoch_10000_lr_0.01_bs_1000000/best_A.pth}"
OUT_DIR="${OUT_DIR:-$REPO/results}"
OURS_EMBS="${OURS_EMBS:-$OUT_DIR/E00/ours_RN50_embeddings.pt}"
PYTHON="${PYTHON:-python}"
DEVICE="${DEVICE:-cuda}"

if [ "${E08_SMOKE:-0}" = "1" ]; then
  RUN_ARGS=(--lambdas 0,5 --epochs 100 --n_boot 200 --probe_steps 200)
  OUT="$OUT_DIR/E08_smoke"
else
  RUN_ARGS=()
  OUT="$OUT_DIR/E08"
fi

# ---- inputs ----
EMB_DIR="$EZPC_ASSETS/CUB-200-2011/embeddings"
missing=0
for f in RN50_classname_embs.pt RN50_concept_matrix.pt RN50_test_embeddings.pt test_ids.pt \
         splits/class_split.pt splits/RN50_seen_train_embs.pt; do
  if [ ! -s "$EMB_DIR/$f" ]; then echo "ERROR: missing $EMB_DIR/$f" >&2; missing=1; fi
done
[ -s "$EZPC_CKPT" ] || { echo "ERROR: missing checkpoint $EZPC_CKPT (set EZPC_CKPT)" >&2; missing=1; }
for f in images.txt image_class_labels.txt train_test_split.txt attributes/image_attribute_labels.txt; do
  [ -s "$CUB_ROOT/$f" ] || { echo "ERROR: missing $CUB_ROOT/$f" >&2; missing=1; }
done
[ "$missing" = "0" ] || exit 1
for f in RN50_train_embeddings.pt train_ids.pt; do
  [ -s "$EMB_DIR/$f" ] || echo "WARNING: $EMB_DIR/$f not found; the training-order check for the linear probe is skipped" >&2
done
[ -s "$OURS_EMBS" ] || echo "WARNING: $OURS_EMBS not found (run run_e00.sh first); the linear-probe baseline may be skipped" >&2

mkdir -p "$OUT"

# ---- environment report (the reported run used torch 2.2.0 and scipy 1.11.4) ----
"$PYTHON" - <<'PY'
import torch, scipy
print("torch", torch.__version__, "scipy", scipy.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
if not torch.__version__.startswith("2.2.0"):
    print(f"WARNING: torch {torch.__version__} differs from the version used for the reported run (2.2.0)")
PY

# shellcheck disable=SC2086
"$PYTHON" "$REPO/code/e08_lambda_sweep.py" \
    --cub_root "$CUB_ROOT" \
    --official_root "$EZPC_ASSETS" \
    --checkpoint "$EZPC_CKPT" \
    --config_dir "$REPO/configs" \
    --out_dir "$OUT" \
    --device "$DEVICE" \
    --ours_embs "$OURS_EMBS" \
    ${RUN_ARGS[@]+"${RUN_ARGS[@]}"} ${E08_ARGS:-}

echo "E08 results: $OUT"
