#!/usr/bin/env bash
set -euo pipefail

python_dirname() {
    python3 - "$1" <<'PY'
import os
import sys
print(os.path.dirname(os.path.realpath(sys.argv[1])))
PY
}

SCRIPT_DIR="$(python_dirname "${BASH_SOURCE[0]}")"

DEFAULT_DATA_ROOT="${SCRIPT_DIR}/data/hw_4_2_data"
DEFAULT_OUTPUT_DIR="${SCRIPT_DIR}/output_p2_default"
DEFAULT_WORKSPACE_ROOT="${SCRIPT_DIR}/.p2_workspace"

ensure_dir() {
    python3 - "$1" <<'PY'
import pathlib
import sys
pathlib.Path(sys.argv[1]).mkdir(parents=True, exist_ok=True)
PY
}

usage() {
    echo "Usage: bash hw4_2.sh <data_root> <output_dir>" >&2
    exit 1
}

if [ "$#" -eq 0 ]; then
    echo "[hw4_2] No arguments supplied, using defaults."
    DATA_ROOT="${DEFAULT_DATA_ROOT}"
    OUTPUT_DIR="${DEFAULT_OUTPUT_DIR}"
elif [ "$#" -eq 2 ]; then
    DATA_ROOT="$1"
    OUTPUT_DIR="$2"
else
    usage
fi

ensure_dir "${OUTPUT_DIR}"
WORKSPACE_ROOT="${HW4_P2_WORKSPACE_ROOT:-$DEFAULT_WORKSPACE_ROOT}"
ensure_dir "${WORKSPACE_ROOT}"

python3 "${SCRIPT_DIR}/p2_runner.py" \
    --data_root "${DATA_ROOT}" \
    --output_dir "${OUTPUT_DIR}" \
    --workspace_root "${WORKSPACE_ROOT}" \
    --learning_rate 2.0e-4 \
    --num_iterations 3000 \
    --densify_start 500 \
    --densify_every 250 \
    --densify_until 2000 \
    --n_views 3 \
    --run_name grading_default \
    --force_retrain true
