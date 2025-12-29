#!/bin/bash
# Usage: bash hw4_1_1.sh [--PRIVATE] [index_txt] [image_pair_root] [model_ckpt_or_name] [output_pose_path]
# Any missing argument falls back to the defaults declared below so you can quickly run simulations.

set -euo pipefail

PRIVATE_MODE=1
# if [[ "${1:-}" == "--PRIVATE" ]]; then
#   PRIVATE_MODE=1
#   shift
# fi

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
PROJECT_ROOT="$SCRIPT_DIR"
PYTHON_SCRIPT="${PROJECT_ROOT}/dust3r_inference.py"

DEFAULT_PUBLIC_INDEX_TXT="${PROJECT_ROOT}/data/hw_4_1_data/public_yaw_80.0_to_90.0.txt"
DEFAULT_PRIVATE_INDEX_TXT="${PROJECT_ROOT}/data/hw_4_1_data/private_yaw_80.0_to_90.0.txt"
DEFAULT_PUBLIC_DATA_ROOT="${PROJECT_ROOT}/data/hw_4_1_data/public/images"
DEFAULT_PRIVATE_DATA_ROOT="${PROJECT_ROOT}/data/hw_4_1_data/private/images"
DEFAULT_PUBLIC_OUTPUT_DIR="${PROJECT_ROOT}/results/public_pairs"
DEFAULT_PRIVATE_OUTPUT_DIR="${PROJECT_ROOT}/results/private_pairs"
DEFAULT_MODEL_PATH="${PROJECT_ROOT}/dust3r/checkpoints/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth"

POSE_BASENAME=${HW4_POSE_BASENAME:-dust3r_pair_predictions.npy}
DEFAULT_PUBLIC_OUTPUT_FILE="${DEFAULT_PUBLIC_OUTPUT_DIR%/}/$POSE_BASENAME"
DEFAULT_PRIVATE_OUTPUT_FILE="${DEFAULT_PRIVATE_OUTPUT_DIR%/}/$POSE_BASENAME"

if [ "$PRIVATE_MODE" -eq 1 ]; then
  DEFAULT_INDEX_TXT="$DEFAULT_PRIVATE_INDEX_TXT"
  DEFAULT_DATA_ROOT="$DEFAULT_PRIVATE_DATA_ROOT"
  DEFAULT_OUTPUT_DIR="$DEFAULT_PRIVATE_OUTPUT_DIR"
  DEFAULT_OUTPUT_FILE="$DEFAULT_PRIVATE_OUTPUT_FILE"
else
  DEFAULT_INDEX_TXT="$DEFAULT_PUBLIC_INDEX_TXT"
  DEFAULT_DATA_ROOT="$DEFAULT_PUBLIC_DATA_ROOT"
  DEFAULT_OUTPUT_DIR="$DEFAULT_PUBLIC_OUTPUT_DIR"
  DEFAULT_OUTPUT_FILE="$DEFAULT_PUBLIC_OUTPUT_FILE"
fi

INDEX_TXT_PATH="${1:-$DEFAULT_INDEX_TXT}"
DATA_ROOT="${2:-$DEFAULT_DATA_ROOT}"
MODEL_PATH="${3:-${HW4_MODEL_PATH:-$DEFAULT_MODEL_PATH}}"
POSE_SAVE_PATH="${4:-$DEFAULT_OUTPUT_FILE}"
OUTPUT_DIR="$(python_dirname "$POSE_SAVE_PATH")"

if [ -z "$MODEL_PATH" ] || [ ! -f "$MODEL_PATH" ]; then
  echo "Model checkpoint not found. Set HW4_MODEL_PATH or pass it as the 3rd argument." >&2
  echo "Usage: bash $(basename "$0") [index_txt] [image_pair_root] <model_ckpt_or_name> [output_pose_path]" >&2
  exit 1
fi

if [ ! -f "$INDEX_TXT_PATH" ]; then
  echo "Index file not found: $INDEX_TXT_PATH" >&2
  exit 1
fi

if [ ! -d "$DATA_ROOT" ]; then
  echo "Image root directory not found: $DATA_ROOT" >&2
  exit 1
fi

ensure_dir "$OUTPUT_DIR"

# Allow overriding GT path via environment variable, otherwise assume it sits next to the images folder.
SKIP_GT_CHECK=0
if [ "$PRIVATE_MODE" -eq 1 ]; then
  SKIP_GT_CHECK=1
  RESOLVED_GT_PATH="${GT_NPY_PATH:-}"
else
  if [ -n "${GT_NPY_PATH:-}" ]; then
    RESOLVED_GT_PATH="$GT_NPY_PATH"
  else
    RESOLVED_GT_PATH="$(dirname "$DATA_ROOT")/gt.npy"
  fi
fi

if [ "$SKIP_GT_CHECK" -eq 0 ] && [ ! -f "$RESOLVED_GT_PATH" ]; then
  echo "Ground-truth npy not found: $RESOLVED_GT_PATH" >&2
  exit 1
fi

EVAL_MODE=${HW4_EVAL_MODE:-R}
HW4_BATCH_SIZE=${HW4_DUST3R_BATCH:-4}
HW4_NUM_WORKERS=${HW4_DUST3R_NUM_WORKERS:-4}
HW4_SEED=${HW4_SEED:-0}
HW4_ALIGN_NITER=${HW4_DUST3R_ALIGN_NITER:-200}
EXTRA_PYTHON_ARGS=()
if [ "$PRIVATE_MODE" -eq 1 ]; then
  EXTRA_PYTHON_ARGS+=(--test_only)
fi

SAVE_DEBUG_JSON=${HW4_SAVE_DEBUG_JSON:-0}
if [ "$SAVE_DEBUG_JSON" -ne 0 ]; then
  EXTRA_PYTHON_ARGS+=(--save_debug_json)
fi

echo "[HW4] Running DUSt3R on original pairs..."
echo " - Index file:        $INDEX_TXT_PATH"
echo " - Image root:        $DATA_ROOT"
echo " - Model checkpoint:  $MODEL_PATH"
echo " - Output dir:        $OUTPUT_DIR"
echo " - Pose output file:  $POSE_SAVE_PATH"
if [ "$PRIVATE_MODE" -eq 1 ]; then
  echo " - Mode:            PRIVATE (skip evaluation, use private data defaults)"
fi

CUDA_LAUNCH_BLOCKING=1 python3 "$PYTHON_SCRIPT" \
  --index_txt_path "$INDEX_TXT_PATH" \
  --gt_npy_path "$RESOLVED_GT_PATH" \
  --data_root "$DATA_ROOT" \
  --output_dir "$OUTPUT_DIR" \
  --model_path "$MODEL_PATH" \
  --eval_mode "$EVAL_MODE" \
  --batch_size "$HW4_BATCH_SIZE" \
  --num_workers "$HW4_NUM_WORKERS" \
  --dust3r_align_niter "$HW4_ALIGN_NITER" \
  --seed "$HW4_SEED" \
  --use_model Dust3R \
  --save_pose_path "$POSE_SAVE_PATH" \
  "${EXTRA_PYTHON_ARGS[@]}"

echo "[HW4] DUSt3R inference finished."
