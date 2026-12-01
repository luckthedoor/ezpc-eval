#!/usr/bin/env bash
# One-time setup on a single workstation. Run it inside a fresh, activated Python 3.10 environment
# (virtualenv or any other environment manager).
#   1. installs the pip packages pinned in the EZPC repository's environment.yml, then the EZPC repository itself
#   2. downloads the public EZPC CUB-200-2011 embeddings and the CUB-200-2011 / RN50 checkpoint
#      with the Hugging Face command line tool (hf)
# CUB-200-2011 itself (images and annotations) is not downloaded here; see README.md.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
require_env EZPC_CODE
EZPC_CODE="$(to_abs "$EZPC_CODE")"
DATA="$(to_abs "${EZPC_ASSETS:-$EZPC_CODE/data}")"

"$PYTHON" -c 'import sys; v = sys.version_info[:2]; print("python", "%d.%d" % v); (v != (3, 10)) and print("warning: the original runs used Python 3.10")'
"$PYTHON" -m pip install "setuptools<70" pip

cd "$EZPC_CODE"
REQ="$(mktemp)"
awk '/^ *- pip:/{p=1;next} p && /^ *- /{sub(/^ *- /,""); sub(/ *#.*/,""); print}' environment.yml > "$REQ"
cat "$REQ"
"$PYTHON" -m pip install -r "$REQ"
"$PYTHON" -m pip install -e .
rm -f "$REQ"
"$PYTHON" -c "import torch, clip, open_clip; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"

# public EZPC assets: CUB embeddings (only the CUB-200-2011 folder) and the CUB / RN50 checkpoint
hf download oonat/ezpc-embeddings --repo-type dataset --local-dir "$DATA" --include "CUB-200-2011/*"
hf download oonat/ezpc-checkpoints --local-dir "$EZPC_CODE" --include "checkpoints/CUB-200-2011_backbone_RN50*"
ls -la "$DATA/CUB-200-2011/embeddings" "$EZPC_CODE"/checkpoints/*
echo "[$(date)] done"
