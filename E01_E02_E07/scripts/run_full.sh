#!/bin/bash
set -euo pipefail
EZPC_STAGE=full
source "$(dirname -- "${BASH_SOURCE[0]}")/_common.sh"
if [[ -n "${EZPC_PILOT_IMAGES:-}" ]]; then
    echo 'Remove the pilot-only size override before full evaluation.' >&2
    exit 2
fi
# A finite end-to-end run: GPU image extraction followed by CPU evaluation.
"$EZPC_PYTHON" -B scripts/verify_environment.py
"$EZPC_PYTHON" -m ezpc_eval prepare-assets --runtime config/runtime.json
"$EZPC_PYTHON" -m ezpc_eval extract --runtime config/runtime.json
exec "$EZPC_PYTHON" -m ezpc_eval evaluate --runtime config/runtime.json
