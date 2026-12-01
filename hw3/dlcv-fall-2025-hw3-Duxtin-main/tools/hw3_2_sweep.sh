#!/bin/bash

# Sweep inference hyperparameters for hw3_2.sh and evaluate metrics.
# Usage:
#   bash tools/hw3_2_sweep.sh [lora_checkpoint] [output_root] [annotation_json] [images_root] [device]
# Each configuration runs with a timeout (default 40 minutes). Results are
# collected in a TSV summary under the chosen output directory. Set MAX_JOBS to
# control parallelism (default 3 concurrent runs).

set -euo pipefail

LORA_CKPT=${1:-./checkpoints/p2_lora/best_lora.pt}
OUTPUT_ROOT=${2:-runs/p2_sweep}
ANNOTATION_JSON=${3:-./hw3_data/p2_data/val.json}
IMAGES_ROOT=${4:-./hw3_data/p2_data/images/val}
DEVICE=${5:-cuda}

TIME_LIMIT=${TIME_LIMIT:-40m}
CIDER_TARGET=${CIDER_TARGET:-0.9}
CLIP_TARGET=${CLIP_TARGET:-0.71}
SEED=${SEED:-42}
VIT_WEIGHTS=${VIT_WEIGHTS:-}
MAX_JOBS=${MAX_JOBS:-3}

mkdir -p "${OUTPUT_ROOT}" "${OUTPUT_ROOT}/logs"

SUMMARY_FILE="${OUTPUT_ROOT}/summary.tsv"
printf 'name\tCIDEr\tCLIPScore\tstatus\tpred_json\n' > "${SUMMARY_FILE}"

if command -v flock >/dev/null 2>&1; then
    HAVE_FLOCK=1
else
    HAVE_FLOCK=0
fi

append_summary() {
    local name=$1
    local cider=$2
    local clip=$3
    local status=$4
    local pred=$5

    if [[ ${HAVE_FLOCK} -eq 1 ]]; then
        {
            flock -x 200
            printf '%s\t%s\t%s\t%s\t%s\n' "$name" "$cider" "$clip" "$status" "$pred" >&200
        } 200>>"${SUMMARY_FILE}"
    else
        printf '%s\t%s\t%s\t%s\t%s\n' "$name" "$cider" "$clip" "$status" "$pred" >> "${SUMMARY_FILE}"
    fi
}

readarray -t CONFIGS <<'EOF_CFG'
fast_greedy|64|0|0|1|1.00|1.10|12|0.00|3|96
retry15_beam3|64|0|0|1|1.00|1.10|12|0.15|3|96
beam2_retry10|70|0|0|2|0.95|1.08|10|0.10|3|96
beam3_short|64|0|0|3|0.90|1.05|8|0.00|3|96
EOF_CFG

declare -a PIDS=()

cleanup_jobs() {
    if (( ${#PIDS[@]} == 0 )); then
        return
    fi
    local live=()
    for pid in "${PIDS[@]}"; do
        if kill -0 "${pid}" 2>/dev/null; then
            live+=("${pid}")
        fi
    done
    PIDS=("${live[@]}")
}

wait_for_slot() {
    while (( ${#PIDS[@]} >= MAX_JOBS )); do
        set +e
        if wait -n 2>/dev/null; then
            :
        else
            local first_pid=${PIDS[0]}
            wait "${first_pid}" 2>/dev/null
        fi
        set -e
        cleanup_jobs
    done
}

run_config() {
    local NAME=$1
    local MAX_TOKENS=$2
    local TEMPERATURE=$3
    local TOP_K=$4
    local BEAM=$5
    local LENGTH_PENALTY=$6
    local REPETITION_PENALTY=$7
    local BATCH=$8
    local RETRY_FRACTION=$9
    local RETRY_BEAM=${10}
    local RETRY_MAX_TOKENS=${11}

    local PRED_JSON="${OUTPUT_ROOT}/${NAME}.json"
    local INFER_LOG="${OUTPUT_ROOT}/logs/${NAME}_infer.log"
    local EVAL_LOG="${OUTPUT_ROOT}/logs/${NAME}_eval.log"
    local RUN_LOG="${OUTPUT_ROOT}/logs/${NAME}.log"

    {
        echo "[INFO] Running configuration '${NAME}'"
        echo "       max_new_tokens=${MAX_TOKENS}, beam=${BEAM}, batch=${BATCH}, retry_fraction=${RETRY_FRACTION}"
    } | tee "${RUN_LOG}"

    rm -f "${PRED_JSON}"

    if ! timeout --foreground "${TIME_LIMIT}" bash hw3_2.sh \
        "${LORA_CKPT}" "${PRED_JSON}" "${ANNOTATION_JSON}" "${DEVICE}" \
        "${MAX_TOKENS}" "${TEMPERATURE}" "${TOP_K}" "${SEED}" "${VIT_WEIGHTS}" \
        "${BEAM}" "${LENGTH_PENALTY}" "${REPETITION_PENALTY}" "${BATCH}" \
        "${RETRY_FRACTION}" "${RETRY_BEAM}" "${RETRY_MAX_TOKENS}" \
        >"${INFER_LOG}" 2>&1; then
        echo "[WARN] Inference for ${NAME} failed or hit timeout (limit ${TIME_LIMIT})." | tee -a "${RUN_LOG}"
        append_summary "${NAME}" "-" "-" "timeout" "${PRED_JSON}"
        return 0
    fi

    local EVAL_OUTPUT
    if ! EVAL_OUTPUT=$(bash hw3_2_eval.sh "${PRED_JSON}" "${ANNOTATION_JSON}" "${IMAGES_ROOT}" 2>&1 | tee "${EVAL_LOG}"); then
        echo "[WARN] Evaluation for ${NAME} failed." | tee -a "${RUN_LOG}"
        append_summary "${NAME}" "-" "-" "eval_failed" "${PRED_JSON}"
        return 0
    fi

    local CIDER
    local CLIP
    CIDER=$(echo "${EVAL_OUTPUT}" | sed -n 's/.*CIDEr: \([0-9.][0-9.]*\).*/\1/p' | tail -n 1)
    CLIP=$(echo "${EVAL_OUTPUT}" | sed -n 's/.*CLIPScore: \([0-9.][0-9.]*\).*/\1/p' | tail -n 1)

    if [[ -z "${CIDER}" || -z "${CLIP}" ]]; then
        echo "[WARN] Could not parse evaluation metrics for ${NAME}." | tee -a "${RUN_LOG}"
        append_summary "${NAME}" "-" "-" "parse_error" "${PRED_JSON}"
        return 0
    fi

    local STATUS="under"
    if awk -v v="${CIDER}" -v t="${CIDER_TARGET}" 'BEGIN {exit !(v+0 >= t+0)}'; then
        if awk -v v="${CLIP}" -v t="${CLIP_TARGET}" 'BEGIN {exit !(v+0 >= t+0)}'; then
            STATUS="meets"
        fi
    fi

    if [[ "${STATUS}" == "meets" ]]; then
        echo "[INFO] ${NAME} hit targets (CIDEr=${CIDER}, CLIPScore=${CLIP})." | tee -a "${RUN_LOG}"
    else
        echo "[INFO] ${NAME} scored CIDEr=${CIDER}, CLIPScore=${CLIP}." | tee -a "${RUN_LOG}"
    fi

    append_summary "${NAME}" "${CIDER}" "${CLIP}" "${STATUS}" "${PRED_JSON}"
    return 0
}

for cfg in "${CONFIGS[@]}"; do
    IFS='|' read -r NAME MAX_TOKENS TEMPERATURE TOP_K BEAM LENGTH_PENALTY REPETITION_PENALTY BATCH RETRY_FRACTION RETRY_BEAM RETRY_MAX_TOKENS <<< "${cfg}"
    wait_for_slot
    run_config "${NAME}" "${MAX_TOKENS}" "${TEMPERATURE}" "${TOP_K}" "${BEAM}" "${LENGTH_PENALTY}" \
        "${REPETITION_PENALTY}" "${BATCH}" "${RETRY_FRACTION}" "${RETRY_BEAM}" "${RETRY_MAX_TOKENS}" &
    PIDS+=("${!}")
    cleanup_jobs
    echo "[INFO] Dispatched '${NAME}' (PID ${!})."
done

set +e
for pid in "${PIDS[@]}"; do
    wait "${pid}"
done
set -e
PIDS=()

echo "[INFO] Sweep finished. Summary saved to ${SUMMARY_FILE}" | tee -a "${OUTPUT_ROOT}/sweep.log"
column -t -s $'\t' "${SUMMARY_FILE}" | tee -a "${OUTPUT_ROOT}/sweep.log"
