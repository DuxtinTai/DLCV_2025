#!/bin/bash
set -euo pipefail
IFS=$'\n\t'
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "${SCRIPT_DIR}"

# Problem 2 inference entry point.
# Usage:
#   bash hw3_2.sh <lora_checkpoint> <output_json> [annotation_json] [device]
#                [max_new_tokens] [temperature] [top_k] [seed] [vit_weights]
#                [beam_size] [length_penalty] [repetition_penalty] [batch]
#                [retry_fraction] [retry_beam_size] [retry_max_new_tokens]
#                [beam_candidates] [clip_weight] [logprob_weight] [clip_device]
#                [deterministic] [clip_rerank] [image_tokens] [visual_bias_beta]
#                [no_repeat_ngram] [keyword_source] [keyword_limit] [keyword_topk]
#                [keyword_bias] [loader_workers] [prefetch_factor] [use_kv_cache]
#                [fast_mode]

LORA_CKPT=${1:-./checkpoints/p2_lora_v6/best_lora.pt}
OUTPUT_JSON=${2:-p2_pred_v6.json}
ANNOTATION_JSON=${3:-./hw3_data/p2_data/val.json}
DEVICE=${4:-cuda}
MAX_NEW_TOKENS=${5:-88}
TEMPERATURE=${6:-0.95}
TOP_K=${7:-0}
SEED=${8:-48}
VIT_WEIGHTS=${9:-}
BEAM_SIZE=${10:-2}
LENGTH_PENALTY=${11:-0.92}
REPETITION_PENALTY=${12:-1.08} #1.08
BATCH_SIZE=${13:-8}
RETRY_FRACTION=${14:-0.0}
RETRY_BEAM_SIZE=${15:-3}
RETRY_MAX_NEW_TOKENS=${16:-96}
BEAM_CANDIDATES=${17:-2}
CLIP_WEIGHT=${18:-0.33}
LOGPROB_WEIGHT=${19:-1.0}
CLIP_DEVICE=${20:-}
DETERMINISTIC=${21:-1}
CLIP_RERANK=${22:-1}
IMAGE_TOKENS=${23:-4}
VISUAL_BIAS_BETA=${24:-0.4}
NO_REPEAT_NGRAM=${25:-3}
KEYWORD_SOURCE=${26:-./hw3_data/p2_data/train.json}
KEYWORD_LIMIT=${27:-256}
KEYWORD_TOPK=${28:-3}
KEYWORD_BIAS=${29:-0.4}
LOADER_WORKERS=${30:-6}
PREFETCH_FACTOR=${31:-4}
USE_KV_CACHE=${32:-1}
FAST_MODE=${33:-0}


if [ "${FAST_MODE}" = "1" ] || [ "${FAST_MODE}" = "true" ] || [ "${FAST_MODE}" = "True" ]; then
    echo "[INFO] Fast mode enabled: lowering beam size, disabling CLIP rerank, and increasing loader throughput."
    BEAM_SIZE=1
    BEAM_CANDIDATES=1
    CLIP_RERANK=0
    BATCH_SIZE=$(( BATCH_SIZE < 12 ? 12 : BATCH_SIZE ))
    LOADER_WORKERS=$(( LOADER_WORKERS < 4 ? 4 : LOADER_WORKERS ))
    PREFETCH_FACTOR=$(( PREFETCH_FACTOR < 4 ? 4 : PREFETCH_FACTOR ))
fi

ARGS=(
    python3 src/p2_infer.py
    --lora_checkpoint "${LORA_CKPT}"
    --output_json "${OUTPUT_JSON}"
    --annotation_file "${ANNOTATION_JSON}"
    --device "${DEVICE}"
    --max_new_tokens "${MAX_NEW_TOKENS}"
    --temperature "${TEMPERATURE}"
    --top_k "${TOP_K}"
    --seed "${SEED}"
    --beam_size "${BEAM_SIZE}"
    --length_penalty "${LENGTH_PENALTY}"
    --repetition_penalty "${REPETITION_PENALTY}"
    --no_repeat_ngram_size "${NO_REPEAT_NGRAM}"
    --batch_size "${BATCH_SIZE}"
    --retry_fraction "${RETRY_FRACTION}"
    --retry_beam_size "${RETRY_BEAM_SIZE}"
    --retry_max_new_tokens "${RETRY_MAX_NEW_TOKENS}"
    --beam_candidates "${BEAM_CANDIDATES}"
    --clip_weight "${CLIP_WEIGHT}"
    --logprob_weight "${LOGPROB_WEIGHT}"
    --image_token_count "${IMAGE_TOKENS}"
    --visual_bias_beta "${VISUAL_BIAS_BETA}"
    --keyword_source "${KEYWORD_SOURCE}"
    --keyword_limit "${KEYWORD_LIMIT}"
    --keyword_topk "${KEYWORD_TOPK}"
    --keyword_bias "${KEYWORD_BIAS}"
    --loader_workers "${LOADER_WORKERS}"
    --prefetch_factor "${PREFETCH_FACTOR}"
)

if [ -n "${VIT_WEIGHTS}" ]; then
    ARGS+=(--vit_weights "${VIT_WEIGHTS}")
fi

if [ -n "${CLIP_DEVICE}" ]; then
    ARGS+=(--clip_device "${CLIP_DEVICE}")
fi

if [ "${DETERMINISTIC}" = "1" ] || [ "${DETERMINISTIC}" = "true" ] || [ "${DETERMINISTIC}" = "True" ]; then
    ARGS+=(--deterministic)
else
    ARGS+=(--non_deterministic)
fi

if [ "${CLIP_RERANK}" = "1" ] || [ "${CLIP_RERANK}" = "true" ] || [ "${CLIP_RERANK}" = "True" ]; then
    ARGS+=(--clip_rerank)
else
    ARGS+=(--no_clip_rerank)
fi

if [ "${USE_KV_CACHE}" = "0" ] || [ "${USE_KV_CACHE}" = "false" ] || [ "${USE_KV_CACHE}" = "False" ]; then
    ARGS+=(--no_kv_cache)
fi

"${ARGS[@]}"
