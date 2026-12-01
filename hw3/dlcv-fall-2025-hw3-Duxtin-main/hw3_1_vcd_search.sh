#!/bin/bash
set -euo pipefail
IFS=$'\n\t'
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "${SCRIPT_DIR}"

# Sweep helper for P1 (VCD hyper-parameters) inspired by the hw3_2 sweep script.
# Usage:
#   bash hw3_1_vcd_search.sh [ann_json] [images_root] [llava_weight] [device] \
#       [pred_prefix] [runs_dir] [target_acc] [seed] [deterministic]

ANN_JSON=${1:-./hw3_data/p1_data/val.json}
IMAGES_ROOT=${2:-./hw3_data/p1_data/images/val}
LLAVA_WEIGHT=${3:-llava-v1.5-7b}
DEVICE=${4:-cuda}
PRED_PREFIX=${5:-p1_vcd}
RUNS_DIR=${6:-runs/p1_vcd_sweep}
TARGET_ACC=${7:-60.0}
BASE_SEED=${8:-42}
DETERMINISTIC=${9:-0}
REPEATS=${REPEATS:-2}

mkdir -p "${RUNS_DIR}"

PRED_PREFIX=${PRED_PREFIX%.json}
SUMMARY_FILE="${RUNS_DIR}/${PRED_PREFIX}_summary.tsv"
echo -e "RunID\tAlpha\tBeta\tNoiseStep\tTemperature\tTopP\tSeed\tAvgAccuracy\tAvgRuntime(s)" > "${SUMMARY_FILE}"

# Define your sweep here.
RUN_IDS=(V1 V2 V3 V4 V5 V6 V7 V8 V9 V10 V11 V12 V13 V14 V15 V16 V17 V18 V19 V20)

ALPHAS=(
  0.58 0.60 0.55 0.62 0.60
  0.58 0.65 0.50 0.55 0.60
  0.58 0.62 0.57 0.63 0.59
  0.61 0.56 0.60 0.54 0.64
)

BETAS=(
  0.05 0.05 0.04 0.06 0.05
  0.04 0.06 0.05 0.05 0.04
  0.05 0.05 0.05 0.06 0.04
  0.05 0.04 0.06 0.05 0.06
)

NOISE_STEPS=(
  160 180 150 180 200
  160 160 150 170 170
  180 160 190 170 180
  190 160 180 140 200
)

TEMPERATURES=(
  0.9 1.0 0.9 0.9 0.9
  1.0 1.0 0.8 0.9 1.0
  0.8 0.9 0.9 1.0 0.9
  1.0 0.9 0.8 0.9 1.0
)

TOP_PS=(
  0.90 0.90 0.85 0.90 0.90
  0.85 0.85 0.95 0.90 0.90
  0.95 0.90 0.90 0.90 0.85
  0.90 0.90 0.95 0.90 0.85
)

SEEDS=(
  $BASE_SEED 77 $BASE_SEED 99 $BASE_SEED
  77 99 $BASE_SEED $BASE_SEED 77
  99 $BASE_SEED 77 99 $BASE_SEED
  77 $BASE_SEED 99 $BASE_SEED 77
)


COUNT=${#RUN_IDS[@]}
if [ "${COUNT}" -ne "${#ALPHAS[@]}" ] || \
   [ "${COUNT}" -ne "${#BETAS[@]}" ]  || \
   [ "${COUNT}" -ne "${#NOISE_STEPS[@]}" ] || \
   [ "${COUNT}" -ne "${#TEMPERATURES[@]}" ] || \
   [ "${COUNT}" -ne "${#TOP_PS[@]}" ] || \
   [ "${COUNT}" -ne "${#SEEDS[@]}" ]; then
    echo "[ERROR] Parameter arrays have mismatched lengths." >&2
    exit 1
fi

best_acc=-1
best_run=""
best_json=""

for ((i = 0; i < COUNT; ++i)); do
    RUN_ID=${RUN_IDS[$i]}
    ALPHA=${ALPHAS[$i]}
    BETA=${BETAS[$i]}
    STEP=${NOISE_STEPS[$i]}
    TEMP=${TEMPERATURES[$i]}
    TOPP=${TOP_PS[$i]}
    SEED=${SEEDS[$i]}

    echo "[INFO] Running ${RUN_ID}: alpha=${ALPHA}, beta=${BETA}, step=${STEP}, temp=${TEMP}, top_p=${TOPP}, seed=${SEED} (repeats=${REPEATS})"

    sum_acc=0
    sum_time=0
    success_runs=0
    best_repeat_acc=-1
    best_repeat_json=""

    for ((r = 1; r <= REPEATS; ++r)); do
        OUT_JSON="${RUNS_DIR}/${PRED_PREFIX}_${RUN_ID}_r${r}.json"
        EVAL_LOG="${RUNS_DIR}/${RUN_ID}_r${r}_eval.log"
        RUN_LOG="${RUNS_DIR}/${RUN_ID}_r${r}_infer.log"

        echo "[INFO]   Repeat ${r}/${REPEATS}"
        SECONDS=0
        if ! bash hw3_1.sh \
            "${ANN_JSON}" \
            "${IMAGES_ROOT}" \
            "${LLAVA_WEIGHT}" \
            "${OUT_JSON}" \
            "${DEVICE}" \
            1 "${ALPHA}" "${BETA}" "${STEP}" \
            0 "${SEED}" "${DETERMINISTIC}" "${TEMP}" "${TOPP}" | tee "${RUN_LOG}"
        then
            echo "[WARN] hw3_1.sh failed for run ${RUN_ID} repeat ${r}, aborting this combo."
            success_runs=0
            break
        fi
        RUNTIME=${SECONDS}

        if ! python3 src/p1_eval.py \
            --golden "${ANN_JSON}" \
            --pred "${OUT_JSON}" \
            --max_examples 0 | tee "${EVAL_LOG}"
        then
            echo "[WARN] Evaluation failed for ${RUN_ID} repeat ${r}, aborting this combo."
            success_runs=0
            break
        fi

        ACC_LINE=$(grep -E "^Accuracy:" "${EVAL_LOG}" | tail -n 1 || true)
        if [ -z "${ACC_LINE}" ]; then
            echo "[WARN] Could not parse accuracy for ${RUN_ID} repeat ${r}, aborting this combo."
            success_runs=0
            break
        fi
        ACC=$(echo "${ACC_LINE}" | awk '{print $2}' | tr -d '%')

        echo "[INFO]   Repeat ${r} accuracy: ${ACC}% | runtime ${RUNTIME}s"
        sum_acc=$(awk "BEGIN {print ${sum_acc} + ${ACC}}")
        sum_time=$(awk "BEGIN {print ${sum_time} + ${RUNTIME}}")
        success_runs=$((success_runs + 1))
        if (( $(awk "BEGIN {print (${ACC} > ${best_repeat_acc})}") )); then
            best_repeat_acc=${ACC}
            best_repeat_json=${OUT_JSON}
        fi
    done

    if [ "${success_runs}" -lt "${REPEATS}" ] || [ "${success_runs}" -eq 0 ]; then
        echo "[INFO] Skipping ${RUN_ID} due to failed repeat."
        continue
    fi

    AVG_ACC=$(awk "BEGIN {print ${sum_acc} / ${success_runs}}")
    AVG_TIME=$(awk "BEGIN {print ${sum_time} / ${success_runs}}")

    echo -e "${RUN_ID}\t${ALPHA}\t${BETA}\t${STEP}\t${TEMP}\t${TOPP}\t${SEED}\t${AVG_ACC}\t${AVG_TIME}" >> "${SUMMARY_FILE}"
    echo "[INFO] ${RUN_ID} average accuracy: ${AVG_ACC}% | average runtime ${AVG_TIME}s"

    if awk -v acc="${AVG_ACC}" -v best="${best_acc}" 'BEGIN { exit !(acc>best) }'; then
        best_acc=${AVG_ACC}
        best_run=${RUN_ID}
        best_json=${best_repeat_json}
        echo "[INFO] New best run ${best_run} with average accuracy ${best_acc}%"
    fi

    if awk -v acc="${AVG_ACC}" -v target="${TARGET_ACC}" 'BEGIN { exit !(acc>=target) }'; then
        echo "[INFO] Target accuracy ${TARGET_ACC}% reached at ${RUN_ID}. Continuing sweep for completeness."
    fi

    echo "-----------------------------"
done

cat <<EOF
[DONE] Sweep complete. Summary: ${SUMMARY_FILE}
Best run: ${best_run} (accuracy ${best_acc}%), predictions: ${best_json}
EOF
