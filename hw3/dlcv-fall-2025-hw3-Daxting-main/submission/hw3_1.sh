#!/bin/bash

ANN_JSON=$1
IMAGES_ROOT=$2
LLAVA_WEIGHT=$3
OUT_JSON=$4
DEVICE=cuda
USE_VCD=1
CD_ALPHA=0.65
CD_BETA=0.06
CD_NOISE_STEP=160
INCLUDE_RAW=0
SEED=99
DETERMINISTIC=0
TEMPERATURE=1.0
TOP_P=0.85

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
