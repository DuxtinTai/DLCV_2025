#!/bin/bash
set -euo pipefail
IFS=$'\n\t'
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "${SCRIPT_DIR}"

# Sweep inference/eval configurations for a fixed LoRA checkpoint.
# Usage:
#   bash hw3_2_inf_eva.sh [output_dir] [pred_prefix] [device] [train_json] [val_json]
#                         [annotation_json] [images_root] [loader_workers]
#                         [prefetch_factor] [use_kv_cache] [skip_train] [fast_mode]

OUTPUT_DIR=${1:-checkpoints/p2_lora_v6}
PRED_PREFIX=${2:-p2_pred_sweep}
PRED_PREFIX=${PRED_PREFIX%.json}
DEVICE=${3:-cuda}
TRAIN_JSON=${4:-./hw3_data/p2_data/train.json}
VAL_JSON=${5:-./hw3_data/p2_data/val.json}
ANNOTATION_JSON=${6:-./hw3_data/p2_data/val.json}
IMAGES_ROOT=${7:-./hw3_data/p2_data/images/val}
LOADER_WORKERS=${8:-6}
PREFETCH_FACTOR=${9:-4}
USE_KV_CACHE=${10:-1}
SKIP_TRAIN=${11:-1}
FAST_MODE=${12:-0}

# Fixed decoding defaults aligned with hw3_2_pipeline.sh
MAX_NEW_TOKENS_DEFAULT=88
TEMPERATURE_DEFAULT=0.8
TOP_K=0
VIT_WEIGHTS=""
BEAM_SIZE=2
BATCH_SIZE=8
RETRY_FRACTION=0.0
RETRY_BEAM_SIZE=3
RETRY_MAX_NEW_TOKENS=96
BEAM_CANDIDATES=2
CLIP_WEIGHT_DEFAULT=0.33
LOGPROB_WEIGHT_DEFAULT=1.0
LENGTH_PENALTY_DEFAULT=0.92
REPETITION_PENALTY_DEFAULT=1.08
VISUAL_BIAS_BETA_DEFAULT=0.4
NO_REPEAT_NGRAM_DEFAULT=3
KEYWORD_TOPK_DEFAULT=3
KEYWORD_BIAS_DEFAULT=0.4
CLIP_DEVICE=${DEVICE}
DETERMINISTIC=1
CLIP_RERANK=1
IMAGE_TOKENS=4
KEYWORD_SOURCE=${TRAIN_JSON}
KEYWORD_LIMIT=256
SEED_DEFAULT=48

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

RUN_IDS=(S1 S2 S3 S4 S5 S6 S7 S8 S9 S10)
TEMPERATURE_VALUES=(0.55 0.7 0.75 0.8 0.85 0.9 0.95 1.0 1.05 1.1)

COUNT=${#RUN_IDS[@]}
if [ ${COUNT} -ne ${#TEMPERATURE_VALUES[@]} ]; then
    echo "[ERROR] Run ID and temperature arrays are misaligned." >&2
    exit 1
fi

SWEEP_DIR="runs/p2_inf_sweep"
mkdir -p "${SWEEP_DIR}"
SUMMARY_FILE="${SWEEP_DIR}/${PRED_PREFIX}_summary.tsv"
echo -e "RunID\tTemperature\tSeed\tCLIP_WEIGHT\tLOGPROB_WEIGHT\tLENGTH_PENALTY\tREPETITION_PENALTY\tNO_REPEAT_NGRAM\tKEYWORD_TOPK\tKEYWORD_BIAS\tVISUAL_BIAS_BETA\tCIDEr\tCLIPScore" > "${SUMMARY_FILE}"

for ((i = 0; i < COUNT; ++i)); do
    RUN_ID=${RUN_IDS[$i]}
    TEMPERATURE=${TEMPERATURE_VALUES[$i]}
    SEED=${SEED_DEFAULT}
    CLIP_WEIGHT=${CLIP_WEIGHT_DEFAULT}
    LOGPROB_WEIGHT=${LOGPROB_WEIGHT_DEFAULT}
    LENGTH_PENALTY=${LENGTH_PENALTY_DEFAULT}
    REPETITION_PENALTY=${REPETITION_PENALTY_DEFAULT}
    NO_REPEAT_NGRAM=${NO_REPEAT_NGRAM_DEFAULT}
    KEYWORD_TOPK=${KEYWORD_TOPK_DEFAULT}
    KEYWORD_BIAS=${KEYWORD_BIAS_DEFAULT}
    VISUAL_BIAS_BETA=${VISUAL_BIAS_BETA_DEFAULT}

    PRED_JSON="${SWEEP_DIR}/${PRED_PREFIX}_${RUN_ID}.json"
    EVAL_LOG="${SWEEP_DIR}/${RUN_ID}_eval.log"

    echo "[INFO] Running ${RUN_ID} (temp=${TEMPERATURE}, seed=${SEED}, clip=${CLIP_WEIGHT}, logprob=${LOGPROB_WEIGHT})"
    bash hw3_2.sh "${BEST_CKPT}" "${PRED_JSON}" "${ANNOTATION_JSON}" "${DEVICE}" \
        ${MAX_NEW_TOKENS_DEFAULT} ${TEMPERATURE} ${TOP_K} ${SEED} "${VIT_WEIGHTS}" \
        ${BEAM_SIZE} ${LENGTH_PENALTY} ${REPETITION_PENALTY} ${BATCH_SIZE} \
        ${RETRY_FRACTION} ${RETRY_BEAM_SIZE} ${RETRY_MAX_NEW_TOKENS} \
        ${BEAM_CANDIDATES} ${CLIP_WEIGHT} ${LOGPROB_WEIGHT} "${CLIP_DEVICE}" \
        ${DETERMINISTIC} ${CLIP_RERANK} ${IMAGE_TOKENS} ${VISUAL_BIAS_BETA} \
        ${NO_REPEAT_NGRAM} "${KEYWORD_SOURCE}" ${KEYWORD_LIMIT} \
        ${KEYWORD_TOPK} ${KEYWORD_BIAS} \
        ${LOADER_WORKERS} ${PREFETCH_FACTOR} ${USE_KV_CACHE} ${FAST_MODE}

    bash hw3_2_eval.sh "${PRED_JSON}" "${ANNOTATION_JSON}" "${IMAGES_ROOT}" | tee "${EVAL_LOG}"
    METRIC_LINE=$(grep 'CIDEr:' "${EVAL_LOG}" | tail -n 1 || true)
    CIDEr=$(echo "${METRIC_LINE}" | awk '{print $2}' || true)
    CLIPScore=$(echo "${METRIC_LINE}" | awk '{print $5}' || true)
    CIDEr=${CIDEr:-NA}
    CLIPScore=${CLIPScore:-NA}

    echo -e "${RUN_ID}\t${TEMPERATURE}\t${SEED}\t${CLIP_WEIGHT}\t${LOGPROB_WEIGHT}\t${LENGTH_PENALTY}\t${REPETITION_PENALTY}\t${NO_REPEAT_NGRAM}\t${KEYWORD_TOPK}\t${KEYWORD_BIAS}\t${VISUAL_BIAS_BETA}\t${CIDEr}\t${CLIPScore}" >> "${SUMMARY_FILE}"
    echo "[INFO] ${RUN_ID} metrics: CIDEr=${CIDEr}, CLIP=${CLIPScore}"
    echo "[INFO] Outputs stored under ${PRED_JSON} and ${EVAL_LOG}"
    echo
    if python3 - "${CIDEr}" "${CLIPScore}" <<'PY'
import sys
cider = sys.argv[1]
clip = sys.argv[2]
try:
    c = float(cider)
    cl = float(clip)
except ValueError:
    sys.exit(1)
sys.exit(0 if (c >= 0.9 and cl >= 0.71) else 1)
PY
    then
        echo "[INFO] Target reached at ${RUN_ID} (CIDEr >= 0.9 and CLIP >= 0.71)."
    fi
    echo "-----------------------------"
done

echo "[DONE] Sweep complete. Summary saved to ${SUMMARY_FILE}"
