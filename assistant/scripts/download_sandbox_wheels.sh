#!/usr/bin/env bash
# Backend-owned arguments only. Download wheels; never build or install on host.
set -euo pipefail

PIP_DOWNLOAD_TIMEOUT_SECONDS=30
PIP_DOWNLOAD_RETRIES=1
PYTHON_BIN="$1"
DESTINATION="$2"
shift 2
exec "$PYTHON_BIN" -I -m pip --isolated download \
  --disable-pip-version-check --no-cache-dir --timeout "$PIP_DOWNLOAD_TIMEOUT_SECONDS" --retries "$PIP_DOWNLOAD_RETRIES" \
  --index-url https://pypi.org/simple --only-binary=:all: \
  --dest "$DESTINATION" "$@"
