#!/usr/bin/env bash
# Helper to run inference with all heads enabled. Override env vars as needed.
set -euo pipefail

# Paths (can be overridden: e.g., INPUT_JSON=... ./run_inference.sh)
INPUT_JSON=${INPUT_JSON:-DLCV_Final1/test.json}
OUTPUT_JSON=${OUTPUT_JSON:-predictions/test_preds.json}
CKPT_DIR=${CKPT_DIR:-ckpt}
CLASSIFIER=${CLASSIFIER:-${CKPT_DIR}/question_classifier_attn_full.pt}

IMG_ROOT=${IMG_ROOT:-DLCV_Final1/test/images}
DEPTH_ROOT=${DEPTH_ROOT:-DLCV_Final1/test/depths}

MCQ_MODEL=${MCQ_MODEL:-${CKPT_DIR}/mcq_resnet.pt}
COUNT_MODEL=${COUNT_MODEL:-${CKPT_DIR}/count_resnet.pt}
DIST_MODEL=${DIST_MODEL:-${CKPT_DIR}/distance_main.best.pt}
DIST_SMALL_MODEL=${DIST_SMALL_MODEL:-${CKPT_DIR}/distance_small.best.pt}

# Allow overriding core paths via CLI flags (supports --foo bar or --foo=bar).
EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --input_json) INPUT_JSON="$2"; shift 2 ;;
    --input_json=*) INPUT_JSON="${1#*=}"; shift ;;
    --output_json) OUTPUT_JSON="$2"; shift 2 ;;
    --output_json=*) OUTPUT_JSON="${1#*=}"; shift ;;
    --img_root) IMG_ROOT="$2"; shift 2 ;;
    --img_root=*) IMG_ROOT="${1#*=}"; shift ;;
    --depth_root) DEPTH_ROOT="$2"; shift 2 ;;
    --depth_root=*) DEPTH_ROOT="${1#*=}"; shift ;;
    --) shift; break ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done
set -- "${EXTRA_ARGS[@]}" "$@"

# Unpack test images if only the tarball is present.
if ! compgen -G "${IMG_ROOT}/*.png" >/dev/null; then
  if [ -f "${IMG_ROOT}/images.tar.gz" ]; then
    echo "Extracting test images to ${IMG_ROOT} ..."
    tar -xvf "${IMG_ROOT}/images.tar.gz" -C "${IMG_ROOT}"
  else
    echo "No PNGs found and no images.tar.gz at ${IMG_ROOT}. Please place test images there." >&2
    exit 1
  fi
fi

mkdir -p "$(dirname "${OUTPUT_JSON}")"

python inference.py \
  --input_json "${INPUT_JSON}" \
  --classifier "${CLASSIFIER}" \
  --output_json "${OUTPUT_JSON}" \
  --depth_folder "${DEPTH_ROOT}" \
  --mcq_model "${MCQ_MODEL}" \
  --mcq_image_root "${IMG_ROOT}" \
  --mcq_depth_root "${DEPTH_ROOT}" \
  --count_model "${COUNT_MODEL}" \
  --count_image_root "${IMG_ROOT}" \
  --distance_model "${DIST_MODEL}" \
  --distance_model_small "${DIST_SMALL_MODEL}" \
  --distance_image_root "${IMG_ROOT}" \
  "$@"
