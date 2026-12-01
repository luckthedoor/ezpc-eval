#!/bin/bash
set -euo pipefail
EZPC_STAGE=evaluate
source "$(dirname -- "${BASH_SOURCE[0]}")/_common.sh"
exec "$EZPC_PYTHON" -m ezpc_eval evaluate --runtime config/runtime.json
