#!/bin/bash
set -euo pipefail
EZPC_STAGE=extract
source "$(dirname -- "${BASH_SOURCE[0]}")/_common.sh"
if [[ -n "${EZPC_PILOT_IMAGES:-}" ]]; then
    echo 'Use scripts/pilot.sh for pilot extraction plus diagnostic evaluation.' >&2
    exit 2
fi
# Verify or download the pinned assets, then encode every CUB image on the GPU.
"$EZPC_PYTHON" -m ezpc_eval prepare-assets --runtime config/runtime.json
exec "$EZPC_PYTHON" -m ezpc_eval extract --runtime config/runtime.json
