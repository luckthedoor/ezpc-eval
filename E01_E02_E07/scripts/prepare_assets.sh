#!/bin/bash
set -euo pipefail
EZPC_STAGE=prepare-assets
source "$(dirname -- "${BASH_SOURCE[0]}")/_common.sh"
exec "$EZPC_PYTHON" -m ezpc_eval prepare-assets --runtime config/runtime.json
