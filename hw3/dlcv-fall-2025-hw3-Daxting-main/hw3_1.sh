#!/bin/bash
set -euo pipefail

to_bool() {
    local val="${1:-1}"
    val=$(printf '%s' "${val}" | tr '[:upper:]' '[:lower:]')
    if [ "${val}" = "0" ] || [ "${val}" = "false" ] || [ "${val}" = "no" ]; then
        return 1
    fi
    return 0
}




# ALPHAS=(
#   0.58 0.60 0.55 0.62 0.60
#   0.58 0.65 0.50 0.55 0.60
#   0.58 0.62 0.57 0.63 0.59
#   0.61 0.56 0.60 0.54 0.64
# )

# BETAS=(
#   0.05 0.05 0.04 0.06 0.05
#   0.04 0.06 0.05 0.05 0.04
#   0.05 0.05 0.05 0.06 0.04
#   0.05 0.04 0.06 0.05 0.06
# )

# NOISE_STEPS=(
#   160 180 150 180 200
#   160 160 150 170 170
#   180 160 190 170 180
#   190 160 180 140 200
# )

# TEMPERATURES=(
#   0.9 1.0 0.9 0.9 0.9
#   1.0 1.0 0.8 0.9 1.0
#   0.8 0.9 0.9 1.0 0.9
#   1.0 0.9 0.8 0.9 1.0
# )

# TOP_PS=(
#   0.90 0.90 0.85 0.90 0.90
#   0.85 0.85 0.95 0.90 0.90
#   0.95 0.90 0.90 0.90 0.85
#   0.90 0.90 0.95 0.90 0.85
# )

# SEEDS=(
#   $BASE_SEED 77 $BASE_SEED 99 $BASE_SEED
#   77 99 $BASE_SEED $BASE_SEED 77
#   99 $BASE_SEED 77 99 $BASE_SEED
#   77 $BASE_SEED 99 $BASE_SEED 77
# )


ANN_JSON=${1:-./hw3_data/p1_data/val.json}
IMAGES_ROOT=${2:-./hw3_data/p1_data/images/val}
LLAVA_WEIGHT=${3:-llava-v1.5-7b}
OUT_JSON=${4:-pred.json}
DEVICE=${5:-cuda}
USE_VCD=${6:-1}
CD_ALPHA=${7:-0.65}
CD_BETA=${8:-0.06}
CD_NOISE_STEP=${9:-160}
INCLUDE_RAW=${10:-1}
SEED=${11:-99}
DETERMINISTIC=${12:-0}
TEMPERATURE=${13:-1.0}
TOP_P=${14:-0.85}

LOCAL_LLAVA_DIR="llava-v1.5-7b"
if [ "${LLAVA_WEIGHT}" = "liuhaotian/llava-v1.5-7b" ] && [ -d "${LOCAL_LLAVA_DIR}" ]; then
    LLAVA_WEIGHT="${LOCAL_LLAVA_DIR}"
fi

if [ ! -d "${LLAVA_WEIGHT}" ] && [ ! -f "${LLAVA_WEIGHT}" ]; then
    if [ -f "llava.tar" ] && [ ! -d "${LOCAL_LLAVA_DIR}" ]; then
        echo "[INFO] Extracting llava.tar to obtain local weights..."
        tar -xf llava.tar
    fi
    if [ -d "${LOCAL_LLAVA_DIR}" ]; then
        LLAVA_WEIGHT="${LOCAL_LLAVA_DIR}"
    elif command -v huggingface-cli >/dev/null 2>&1; then
        SANITIZED_NAME=$(echo "${LLAVA_WEIGHT}" | tr '/:' '__')
        HF_CACHE_DIR="./cache/llava/${SANITIZED_NAME}"
        mkdir -p "${HF_CACHE_DIR}"
        echo "[INFO] Attempting to download ${LLAVA_WEIGHT} via huggingface-cli to ${HF_CACHE_DIR}"
        huggingface-cli download "${LLAVA_WEIGHT}" \
            --local-dir "${HF_CACHE_DIR}" \
            --local-dir-use-symlinks False || echo "[WARN] huggingface-cli download failed; continuing with provided identifier."
        if find "${HF_CACHE_DIR}" -type f \( -name '*.bin' -o -name '*.pt' -o -name '*.pth' -o -name '*.safetensors' \) | head -n 1 >/dev/null; then
            LLAVA_WEIGHT="${HF_CACHE_DIR}"
        else
            echo "[WARN] Downloaded directory ${HF_CACHE_DIR} does not contain model weights."
        fi
    else
        echo "[WARN] huggingface-cli not found and no local llava weights directory available."
    fi
fi

CMD=(python3 src/p1_llava_infer.py
            --ann_json "${ANN_JSON}"
            --images_root "${IMAGES_ROOT}"
            --llava_weight "${LLAVA_WEIGHT}"
            --out_json "${OUT_JSON}"
            --device "${DEVICE}"
            --seed "${SEED}"
            --temperature "${TEMPERATURE}"
            --top_p "${TOP_P}")

if to_bool "${DETERMINISTIC}"; then
    CMD+=(--deterministic)
fi

if to_bool "${INCLUDE_RAW}"; then
    CMD+=(--include_raw)
fi

if to_bool "${USE_VCD}"; then
    CMD+=(--use_vcd --cd_alpha "${CD_ALPHA}" --cd_beta "${CD_BETA}" --cd_noise_step "${CD_NOISE_STEP}")
fi

if to_bool "${INCLUDE_RAW}"; then
    INCLUDE_RAW_STATUS="on"
else
    INCLUDE_RAW_STATUS="off"
fi

if to_bool "${USE_VCD}"; then
    VCD_STATUS="on"
    VCD_EXTRA=" (alpha=${CD_ALPHA}, beta=${CD_BETA}, noise_step=${CD_NOISE_STEP})"
else
    VCD_STATUS="off"
    VCD_EXTRA=""
fi

echo "[INFO] Launching hw3_1 inference with device=${DEVICE}, include_raw=${INCLUDE_RAW_STATUS}, vcd=${VCD_STATUS}${VCD_EXTRA}"
printf -v CMD_STR '%q ' "${CMD[@]}"
CMD_STR="${CMD_STR% }"
echo "[DEBUG] Full command: ${CMD_STR}"

"${CMD[@]}"


# REQ=19000
# INTERVAL=10
# GPU=1 

# while true; do
#     FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | sed -n "$((GPU+1))p")
#     echo "[INFO] GPU${GPU} Free VRAM: ${FREE} MB"
#     if [ "$FREE" -ge "$REQ" ]; then
#         python3 src/p1_llava_infer.py \
#             --ann_json ./hw3_data/p1_data/val.json \
#             --images_root ./hw3_data/p1_data/images/val \
#             --llava_weight llava-v1.5-7b \
#             --out_json pred.json
#         break
#     fi
#     sleep $INTERVAL
# done        

          
