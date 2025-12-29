#!/bin/bash
# Usage: bash hw4_1_2.sh [--PRIVATE] [index_txt] [original_pair_dir] [interpolated_dir] [model_ckpt_or_name] [output_pose_file]
# Follows HW4 spec, but defaults are provided for quick testing.

set -euo pipefail

PRIVATE_MODE=0
if [[ "${1:-}" == "--PRIVATE" ]]; then
  PRIVATE_MODE=1
  shift
fi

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
PYTHON_SCRIPT="${SCRIPT_DIR}/dust3r_inference.py"

PROJECT_ROOT="$SCRIPT_DIR"
DEFAULT_PUBLIC_INDEX_TXT="${PROJECT_ROOT}/data/hw_4_1_data/public_yaw_80.0_to_90.0.txt"
DEFAULT_PRIVATE_INDEX_TXT="${PROJECT_ROOT}/data/hw_4_1_data/private_yaw_80.0_to_90.0.txt"
DEFAULT_PUBLIC_DATA_ROOT="${PROJECT_ROOT}/data/hw_4_1_data/public/images"
DEFAULT_PRIVATE_DATA_ROOT="${PROJECT_ROOT}/data/hw_4_1_data/private/images"
DEFAULT_PUBLIC_INTERP_ROOT="${PROJECT_ROOT}/data/hw_4_1_data/public/interpolated_images"
DEFAULT_PRIVATE_INTERP_ROOT="${PROJECT_ROOT}/data/hw_4_1_data/private/interpolated_images"
DEFAULT_MODEL_PATH="${PROJECT_ROOT}/dust3r/checkpoints/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth"
DEFAULT_PUBLIC_POSE_OUT="${PROJECT_ROOT}/results/public_interpolated/dust3r_interp_predictions.npy"
DEFAULT_PRIVATE_POSE_OUT="${PROJECT_ROOT}/results/private_interpolated/dust3r_interp_predictions.npy"

if [ "$PRIVATE_MODE" -eq 1 ]; then
  DEFAULT_INDEX_TXT="$DEFAULT_PRIVATE_INDEX_TXT"
  DEFAULT_DATA_ROOT="$DEFAULT_PRIVATE_DATA_ROOT"
  DEFAULT_INTERP_ROOT="$DEFAULT_PRIVATE_INTERP_ROOT"
  DEFAULT_POSE_OUT="$DEFAULT_PRIVATE_POSE_OUT"
else
  DEFAULT_INDEX_TXT="$DEFAULT_PUBLIC_INDEX_TXT"
  DEFAULT_DATA_ROOT="$DEFAULT_PUBLIC_DATA_ROOT"
  DEFAULT_INTERP_ROOT="$DEFAULT_PUBLIC_INTERP_ROOT"
  DEFAULT_POSE_OUT="$DEFAULT_PUBLIC_POSE_OUT"
fi

INDEX_TXT_PATH="${1:-$DEFAULT_INDEX_TXT}"
DATA_ROOT="${2:-$DEFAULT_DATA_ROOT}"
INTERP_ROOT="${3:-$DEFAULT_INTERP_ROOT}"
MODEL_PATH="${4:-${HW4_MODEL_PATH:-$DEFAULT_MODEL_PATH}}"
POSE_OUTPUT_PATH="${5:-$DEFAULT_POSE_OUT}"

if [ -z "$MODEL_PATH" ]; then
  echo "Model checkpoint missing. Set HW4_MODEL_PATH or pass it as argument." >&2
  echo "Usage: bash $(basename "$0") [index_txt] [original_pair_dir] [interpolated_dir] <model_ckpt_or_name> [output_pose_file]" >&2
  exit 1
fi

if [ ! -f "$INDEX_TXT_PATH" ]; then
  echo "Index file not found: $INDEX_TXT_PATH" >&2
  exit 1
fi

if [ ! -d "$DATA_ROOT" ]; then
  echo "Original image directory not found: $DATA_ROOT" >&2
  exit 1
fi

if [ ! -d "$INTERP_ROOT" ]; then
  echo "Interpolated image directory not found: $INTERP_ROOT" >&2
  exit 1
fi

if [ ! -f "$MODEL_PATH" ]; then
  echo "Model checkpoint not found: $MODEL_PATH" >&2
  exit 1
fi

POSE_DIR="$(dirname "$POSE_OUTPUT_PATH")"
ensure_dir "$POSE_DIR"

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
HW4_ALIGN_NITER=${HW4_DUST3R_ALIGN_NITER:-400}
EXTRA_PYTHON_ARGS=()
if [ "$PRIVATE_MODE" -eq 1 ]; then
  EXTRA_PYTHON_ARGS+=(--test_only)
fi

# Interpolated sequence controls (override via env if desired)
# Interpolated sequence controls (override via env if desired)
export HW4_INTERP_ITER_MAX=10
export HW4_INTERP_MIN_SELECTED=6
export HW4_INTERP_PAIRWISE_CHAIN=0
export HW4_INTERP_GAP_THRESHOLD=0.06
export HW4_INTERP_POS_JUMP_MAX=0.08
export HW4_INTERP_PIXEL_JUMP_MAX=0.1
export HW4_INTERP_CONF_THRESHOLD=0.75
export HW4_INTERP_MEDIUM_CONF_THRESHOLD=0.7
export HW4_INTERP_MEDIUM_FRAME_COUNT=8
export HW4_INTERP_HEAVY_CONF_THRESHOLD=0.65
export HW4_INTERP_HEAVY_ITER_MAX=12
export HW4_INTERP_HEAVY_ALIGN_MULT=5.0
export HW4_INTERP_COMBO_CONF_THRESHOLD=0.7
export HW4_INTERP_COMBO_MIN_FRAMES=3
export HW4_INTERP_COMBO_MAX_FRAMES=10
export HW4_INTERP_COMBO_MAX_VARIANTS=60
export HW4_INTERP_MULTI_CONF_MARGIN=0.2




echo "[HW4] Running DUSt3R with interpolated sequences..."
echo " - Index:        $INDEX_TXT_PATH"
echo " - Original dir: $DATA_ROOT"
echo " - Interp dir:   $INTERP_ROOT"
echo " - Checkpoint:   $MODEL_PATH"
echo " - Output file:  $POSE_OUTPUT_PATH"
if [ "$PRIVATE_MODE" -eq 1 ]; then
  echo " - Mode:         PRIVATE (skip evaluation, use private data defaults)"
fi
#CUDA_VISIBLE_DEVICES=1 
CUDA_VISIBLE_DEVICES=1 CUDA_LAUNCH_BLOCKING=1 python3 "$PYTHON_SCRIPT" \
  --index_txt_path "$INDEX_TXT_PATH" \
  --gt_npy_path "$RESOLVED_GT_PATH" \
  --data_root "$DATA_ROOT" \
  --interpolated_dir "$INTERP_ROOT" \
  --use_original_endpoints \
  --output_dir "$POSE_DIR" \
  --model_path "$MODEL_PATH" \
  --eval_mode "$EVAL_MODE" \
  --batch_size "$HW4_BATCH_SIZE" \
  --num_workers "$HW4_NUM_WORKERS" \
  --dust3r_align_niter "$HW4_ALIGN_NITER" \
  --seed "$HW4_SEED" \
  --use_model Dust3R \
  --save_pose_path "$POSE_OUTPUT_PATH" \
  --save_debug_json \
  "${EXTRA_PYTHON_ARGS[@]}"

echo "[HW4] Interpolated inference completed."
