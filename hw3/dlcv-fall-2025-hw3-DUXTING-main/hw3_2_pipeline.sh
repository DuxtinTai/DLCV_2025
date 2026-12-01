#!/bin/bash
set -euo pipefail
IFS=$'\n\t'
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "${SCRIPT_DIR}"

# Full pipeline wrapper for Problem 2: train -> inference -> evaluation.
# Usage:
#   bash hw3_2_pipeline.sh <output_dir> <pred_json> [device] [train_json] [val_json] [annotation_json] [images_root]
#                        [loader_workers] [prefetch_factor] [use_kv_cache] [skip_train] [fast_mode]

OUTPUT_DIR=${1:-checkpoints/p2_lora_v7}
PRED_JSON=${2:-p2_pred_v7_1.json}
DEVICE=${3:-cuda}
TRAIN_JSON=${4:-./hw3_data/p2_data/train.json}
VAL_JSON=${5:-./hw3_data/p2_data/val.json}
ANNOTATION_JSON=${6:-./hw3_data/p2_data/val.json}
IMAGES_ROOT=${7:-./hw3_data/p2_data/images/val}
LOADER_WORKERS=${8:-6}
PREFETCH_FACTOR=${9:-4}
USE_KV_CACHE=${10:-1}
SKIP_TRAIN=${11:-0}
FAST_MODE=${12:-0}

if [ "${SKIP_TRAIN}" = "0" ] || [ "${SKIP_TRAIN}" = "false" ] || [ "${SKIP_TRAIN}" = "False" ]; then
    bash hw3_2_train.sh "${OUTPUT_DIR}" "${TRAIN_JSON}" "${VAL_JSON}" "${DEVICE}"
else
    echo "[INFO] Skipping training stage as requested."
fi

BEST_CKPT="${OUTPUT_DIR}/best_lora.pt"
if [ ! -f "${BEST_CKPT}" ]; then
    echo "[WARN] best_lora.pt not found; falling back to latest epoch checkpoint."
    BEST_CKPT=$(ls "${OUTPUT_DIR}"/lora_epoch*.pt | sort | tail -n 1)
fi

bash hw3_2.sh "${BEST_CKPT}" "${PRED_JSON}" "${ANNOTATION_JSON}" "${DEVICE}" \
    88 0.8 0 42 "" 2 0.92 1.08 8 0.0 3 96 2 0.33 1.0 "${DEVICE}" 1 1 4 0.4 3 "${TRAIN_JSON}" 256 3 0.4 \
    "${LOADER_WORKERS}" "${PREFETCH_FACTOR}" "${USE_KV_CACHE}" "${FAST_MODE}"

bash hw3_2_eval.sh "${PRED_JSON}" "${ANNOTATION_JSON}" "${IMAGES_ROOT}"


# LORA_CKPT=${1:-./checkpoints/p2_lora/best_lora.pt}
# OUTPUT_JSON=${2:-p2_pred_v5.json}
# ANNOTATION_JSON=${3:-./hw3_data/p2_data/val.json}
# DEVICE=${4:-cuda}
# MAX_NEW_TOKENS=${5:-88}
# TEMPERATURE=${6:-0.8}
# TOP_K=${7:-0}
# SEED=${8:-42}
# VIT_WEIGHTS=${9:-}
# BEAM_SIZE=${10:-2}
# LENGTH_PENALTY=${11:-0.92}
# REPETITION_PENALTY=${12:-1.08}
# BATCH_SIZE=${13:-8}
# RETRY_FRACTION=${14:-0.0}
# RETRY_BEAM_SIZE=${15:-3}
# RETRY_MAX_NEW_TOKENS=${16:-96}
# BEAM_CANDIDATES=${17:-2}
# CLIP_WEIGHT=${18:-0.33}
# LOGPROB_WEIGHT=${19:-1.0}
# CLIP_DEVICE=${20:-}
# DETERMINISTIC=${21:-1}
# CLIP_RERANK=${22:-1}
# IMAGE_TOKENS=${23:-4}
# VISUAL_BIAS_BETA=${24:-0.4}
# NO_REPEAT_NGRAM=${25:-3}
# KEYWORD_SOURCE=${26:-./hw3_data/p2_data/train.json}
# KEYWORD_LIMIT=${27:-256}
# KEYWORD_TOPK=${28:-3}
# KEYWORD_BIAS=${29:-0.4}
# LOADER_WORKERS=${30:-6}
# PREFETCH_FACTOR=${31:-4}
# USE_KV_CACHE=${32:-1}
# FAST_MODE=${33:-0}
