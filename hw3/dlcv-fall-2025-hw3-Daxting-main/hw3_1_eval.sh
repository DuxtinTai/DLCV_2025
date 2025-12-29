#!/bin/bash

# Evaluation helper for HW3 P1 predictions.
# Usage: bash hw3_1_eval.sh <golden_json> <pred_json> [max_examples]
# Example:
#   bash hw3_1_eval.sh ./hw3_data/p1_data/val.json pred.json 5

GOLDEN_JSON=${1:-./hw3_data/p1_data/val.json}
PRED_JSON=${2:-pred.json}
MAX_EXAMPLES=${3:-5}

python3 src/p1_eval.py \
    --golden "${GOLDEN_JSON}" \
    --pred "${PRED_JSON}" \
    --max_examples "${MAX_EXAMPLES}"
