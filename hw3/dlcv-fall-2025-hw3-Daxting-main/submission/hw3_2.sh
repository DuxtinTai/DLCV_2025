#!/bin/bash

LORA_CKPT="lora_model.pt"
images_root=$1
OUTPUT_JSON=$2
BASE_MODEL_PATH=$3
DEVICE=cuda
MAX_NEW_TOKENS=88
TEMPERATURE=0.95
TOP_K=0
SEED=48
VIT_WEIGHTS=
BEAM_SIZE=2
LENGTH_PENALTY=0.92
REPETITION_PENALTY=1.08
BATCH_SIZE=8
RETRY_FRACTION=0.0
RETRY_BEAM_SIZE=3
RETRY_MAX_NEW_TOKENS=96
BEAM_CANDIDATES=2
CLIP_WEIGHT=0.33
LOGPROB_WEIGHT=1.0
CLIP_DEVICE=
DETERMINISTIC=1
CLIP_RERANK=1
IMAGE_TOKENS=4
VISUAL_BIAS_BETA=0.4
NO_REPEAT_NGRAM=3
KEYWORD_SOURCE=./src/train.json
KEYWORD_LIMIT=256
KEYWORD_TOPK=3
KEYWORD_BIAS=0.4
LOADER_WORKERS=6
PREFETCH_FACTOR=4
USE_KV_CACHE=1
FAST_MODE=0


ARGS=(
    python3 src/p2_infer.py
    --base_checkpoint "${BASE_MODEL_PATH}"
    --lora_checkpoint "${LORA_CKPT}"
    --output_json "${OUTPUT_JSON}"
    --images_root "${images_root}"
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
