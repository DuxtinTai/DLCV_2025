#!/bin/bash

# Problem 2 evaluation entry point.
# Usage:
#   bash hw3_2_eval.sh <pred_json> [annotation_json] [images_root]

PRED_JSON=${1:-/home/sttai/hw3/dlcv-fall-2025-hw3-Daxting-main/submission/p2_pred.json}
ANNOTATION_JSON=${2:-./hw3_data/p2_data/val.json}
IMAGES_ROOT=${3:-./hw3_data/p2_data/images/val}

python3 evaluate.py \
    --pred_file "${PRED_JSON}" \
    --annotation_file "${ANNOTATION_JSON}" \
    --images_root "${IMAGES_ROOT}"
