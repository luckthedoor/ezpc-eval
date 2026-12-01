#!/usr/bin/env bash
# Auxiliary: concept-to-attribute mapping, E01/E02 previews and a Top-10 label check  -> $OUT_DIR/concept_attr
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
require_env EZPC_CODE
show_gpu
"$PYTHON" "$HERE/../xai/concept_attr.py" --out "$OUT_DIR/concept_attr"
echo "[$(date)] done"
