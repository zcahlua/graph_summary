#!/usr/bin/env bash
set -euo pipefail
base="$(cd -- "$(dirname -- "$0")" && pwd -P)"
exec "${PYTHON_BIN:-python3}" -B -u "$base/run_all.py" "$@"
