#!/bin/bash
# Compute per-case rotation/translation errors for pair & interpolated predictions.

set -euo pipefail

python_dirname() {
  python3 - "$1" <<'PY'
import os
import sys
print(os.path.dirname(os.path.realpath(sys.argv[1])))
PY
}

ensure_dir() {
  python3 - "$1" <<'PY'
import pathlib
import sys
pathlib.Path(sys.argv[1]).mkdir(parents=True, exist_ok=True)
PY
}

SCRIPT_DIR="$(python_dirname "$0")"

GT_PATH="${1:-${SCRIPT_DIR}/data/hw_4_1_data/public/gt.npy}"
PAIR_PATH="${2:-${SCRIPT_DIR}/results/public_pairs/dust3r_pair_predictions.npy}"
INTERP_PATH="${3:-${SCRIPT_DIR}/results/public_interpolated/dust3r_interp_predictions_v2.npy}"

OUTPUT_DIR="${SCRIPT_DIR}/results/all_cases/mre"
ensure_dir "$OUTPUT_DIR"

python3 "${SCRIPT_DIR}/tools/eval_all_cases_mre.py" \
  --gt_npy_path "$GT_PATH" \
  --pair_pose_path "$PAIR_PATH" \
  --interp_pose_path "$INTERP_PATH" \
  --output_dir "$OUTPUT_DIR"
