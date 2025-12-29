#!/bin/bash
# Export pair & interpolated DUSt3R point clouds for every public case.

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

INDEX_PATH="${1:-${SCRIPT_DIR}/data/hw_4_1_data/public_yaw_80.0_to_90.0.txt}"
DATA_ROOT="${2:-${SCRIPT_DIR}/data/hw_4_1_data/public/images}"
INTERP_DIR="${3:-${SCRIPT_DIR}/data/hw_4_1_data/public/interpolated_images}"
MODEL_PATH="${4:-${SCRIPT_DIR}/dust3r/checkpoints/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth}"
GT_PATH="${SCRIPT_DIR}/data/hw_4_1_data/public/gt.npy"

PAIR_OUT_DIR="${SCRIPT_DIR}/results/all_cases/pcd_pair"
INTERP_OUT_DIR="${SCRIPT_DIR}/results/all_cases/pcd_interp_v2"
ensure_dir "$PAIR_OUT_DIR"
ensure_dir "$INTERP_OUT_DIR"

read -r -a CASE_IDS <<< "$(
  GT_PATH="$GT_PATH" python3 - <<'PY'
import numpy as np
import os
gt_path = os.environ["GT_PATH"]
data = np.load(gt_path, allow_pickle=True).item()
print(" ".join(str(k) for k in sorted(data.keys())))
PY
)"

for case_id in "${CASE_IDS[@]}"; do
  pair_ply="${PAIR_OUT_DIR}/${case_id}.ply"
  if ! CUDA_VISIBLE_DEVICES=1 CUDA_LAUNCH_BLOCKING=1 python3 "${SCRIPT_DIR}/tools/export_case_pointcloud.py" \
    --index_txt_path "$INDEX_PATH" \
    --data_root "$DATA_ROOT" \
    --gt_npy_path "$GT_PATH" \
    --model_path "$MODEL_PATH" \
    --case_id "$case_id" \
    --mode pair \
    --output_ply_path "$pair_ply"; then
    echo "[WARN] Pair PLY export failed for case ${case_id}" >&2
    continue
  fi

  interp_ply="${INTERP_OUT_DIR}/${case_id}.ply"
  if ! CUDA_VISIBLE_DEVICES=1 CUDA_LAUNCH_BLOCKING=1 python3 "${SCRIPT_DIR}/tools/export_case_pointcloud.py" \
    --index_txt_path "$INDEX_PATH" \
    --data_root "$DATA_ROOT" \
    --interpolated_dir "$INTERP_DIR" \
    --gt_npy_path "$GT_PATH" \
    --model_path "$MODEL_PATH" \
    --case_id "$case_id" \
    --mode interp \
    --output_ply_path "$interp_ply"; then
    echo "[WARN] Interp PLY export failed for case ${case_id}" >&2
    continue
  fi

  echo "Exported pair + interp PLY for case ${case_id}"
done
