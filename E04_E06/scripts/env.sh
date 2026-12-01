# Shared settings, sourced by every script in this folder.
# Export the variables before running a script, or edit the defaults here.
# EZPC_CODE has no default and must be set; the other locations are derived from it when left empty.

# Checkout of the EZPC reference implementation (provides utils.py and test.py).
export EZPC_CODE="${EZPC_CODE:-}"
# EZPC data root, laid out like the EZPC repository's data/ folder:
#   CUB-200-2011/embeddings/ (public EZPC embeddings), CUB-200-2011/config/, ImageNet/config/
# Empty: <EZPC_CODE>/data
export EZPC_ASSETS="${EZPC_ASSETS:-}"
# CUB-200-2011 folder (images/, images.txt, image_class_labels.txt, train_test_split.txt, bounding_boxes.txt,
# parts/, attributes/, optional segmentations/). Empty: <EZPC_ASSETS>/CUB-200-2011
export CUB_ROOT="${CUB_ROOT:-}"
# Public EZPC checkpoint (CUB-200-2011, RN50, lambda 5). Empty:
#   <EZPC_CODE>/checkpoints/CUB-200-2011_backbone_RN50_weight_5.0_epoch_10000_lr_0.01_bs_1000000/best_A.pth
export EZPC_CKPT="${EZPC_CKPT:-}"
# Download cache for the CLIP RN50 weights. Empty: the clip package's default cache.
export CLIP_CACHE="${CLIP_CACHE:-}"
# Root folder for all outputs.
export OUT_DIR="${OUT_DIR:-results}"
# Python interpreter of the environment described in README.md.
export PYTHON="${PYTHON:-python}"

require_env() {
    local v
    for v in "$@"; do
        if [ -z "${!v:-}" ]; then
            echo "error: $v is not set (see scripts/env.sh and README.md)" >&2
            exit 1
        fi
    done
}

to_abs() {
    case "$1" in
        /*) printf '%s\n' "$1" ;;
        *) printf '%s\n' "$PWD/$1" ;;
    esac
}

show_gpu() {
    echo "[$(date)] gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo none)"
}
