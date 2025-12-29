#!/bin/bash

# Problem 2 training entry point.
# Usage:
#   bash hw3_2_train.sh <output_dir> [train_json] [val_json] [device] [rank] [alpha] [dropout] [epochs] [batch] [lr] [weight_decay] [grad_accum] [warmup_steps] [seed] [vit_weights]

# OUTPUT_DIR=${1:-checkpoints/p2_lora}
# TRAIN_JSON=${2:-./hw3_data/p2_data/train.json}
# VAL_JSON=${3:-./hw3_data/p2_data/val.json}
# DEVICE=${4:-cuda}
# LORA_RANK=${5:-6}
# LORA_ALPHA=${6:-18}
# LORA_DROPOUT=${7:-0.08}
# EPOCHS=${8:-8}
# BATCH_SIZE=${9:-32}
# LR=${10:-2.5e-4}
# WEIGHT_DECAY=${11:-0.02}
# GRAD_ACCUM=${12:-2}
# WARMUP_STEPS=${13:-1500}




OUTPUT_DIR=${1:-checkpoints/p2_lora}
TRAIN_JSON=${2:-./hw3_data/p2_data/train.json}
VAL_JSON=${3:-./hw3_data/p2_data/val.json}
DEVICE=${4:-cuda}
LORA_RANK=${5:-6}
LORA_ALPHA=${6:-24}
LORA_DROPOUT=${7:-0.10}
EPOCHS=${8:-8}
BATCH_SIZE=${9:-16}
LR=${10:-3e-4}
WEIGHT_DECAY=${11:-0.025}
GRAD_ACCUM=${12:-2}
WARMUP_STEPS=${13:-1800}




SEED=${14:-42}
VIT_WEIGHTS=${15:-}

if [ -z "${VIT_WEIGHTS}" ]; then
    VIT_CACHE_DIR=./cache/vit_base_patch16_224
    if command -v huggingface-cli >/dev/null 2>&1; then
        echo "[INFO] Attempting to download ViT weights to ${VIT_CACHE_DIR}"
        huggingface-cli download timm/vit_base_patch16_224.augreg2_in21k_ft_in1k \
            --local-dir "${VIT_CACHE_DIR}" \
            --local-dir-use-symlinks False || echo "[WARN] huggingface-cli download failed; using existing cache if any."
    else
        echo "[WARN] huggingface-cli not found; skipping automatic ViT download."
    fi

    if [ -f "${VIT_CACHE_DIR}/pytorch_model.bin" ]; then
        VIT_WEIGHTS="${VIT_CACHE_DIR}/pytorch_model.bin"
    else
        CANDIDATE=$(find "${VIT_CACHE_DIR}" -maxdepth 1 -type f \( -name "*.bin" -o -name "*.pt" -o -name "*.pth" -o -name "*.safetensors" \) 2>/dev/null | head -n 1)
        if [ -n "${CANDIDATE}" ]; then
            VIT_WEIGHTS="${CANDIDATE}"
        fi
    fi
fi

ARGS=(
    python3 src/p2_train_lora.py
    --train_json "${TRAIN_JSON}"
    --val_json "${VAL_JSON}"
    --output_dir "${OUTPUT_DIR}"
    --device "${DEVICE}"
    --lora_rank "${LORA_RANK}"
    --lora_alpha "${LORA_ALPHA}"
    --lora_dropout "${LORA_DROPOUT}"
    --epochs "${EPOCHS}"
    --batch_size "${BATCH_SIZE}"
    --lr_lora "${LR}"
    --lr_projector "${LR}"
    --lr_vit "${LR}"
    --weight_decay "${WEIGHT_DECAY}"
    --grad_accum_steps "${GRAD_ACCUM}"
    --warmup_steps "${WARMUP_STEPS}"
    --seed "${SEED}"
    --max_length 64
)

if [ -n "${VIT_WEIGHTS}" ]; then
    ARGS+=(--vit_weights "${VIT_WEIGHTS}")
fi

"${ARGS[@]}"
