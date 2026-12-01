#!/bin/bash
set -euo pipefail
EZPC_STAGE=pilot
source "$(dirname -- "${BASH_SOURCE[0]}")/_common.sh"
pilot_images="${EZPC_PILOT_IMAGES:-64}"
[[ "$pilot_images" =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid pilot image count' >&2; exit 2; }
"$EZPC_PYTHON" -m ezpc_eval prepare-assets --runtime config/runtime.json
"$EZPC_PYTHON" -m ezpc_eval extract --runtime config/runtime.json --pilot-images "$pilot_images"
exec "$EZPC_PYTHON" -m ezpc_eval evaluate --runtime config/runtime.json --diagnostic
