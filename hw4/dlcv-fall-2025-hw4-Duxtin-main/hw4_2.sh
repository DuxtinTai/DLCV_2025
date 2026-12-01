#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

DEFAULT_DATA_ROOT="${SCRIPT_DIR}/data/hw_4_2_data"
DEFAULT_OUTPUT_DIR="${SCRIPT_DIR}/output_p2_default"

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

mkdir -p "${OUTPUT_DIR}"

python3 p2_runner.py \
    --data_root "${DATA_ROOT}" \
    --output_dir "${OUTPUT_DIR}" \
    --learning_rate 2.0e-4 \
    --num_iterations 3000 \
    --densify_start 500 \
    --densify_every 250 \
    --densify_until 2000 \
    --n_views 3 \
    --run_name grading_default \
    --force_retrain true
