#!/bin/bash
set -euo pipefail

# Usage:
#   bash hw3_1_repeat.sh [runs] [deterministic_flag]
# Example:
#   bash hw3_1_repeat.sh 5 0

RUNS=${1:-10}
DETERMINISTIC=${2:-0}

ANN_JSON=${ANN_JSON:-./hw3_data/p1_data/val.json}
IMAGES_ROOT=${IMAGES_ROOT:-./hw3_data/p1_data/images/val}
LLAVA_WEIGHT=${LLAVA_WEIGHT:-llava-v1.5-7b}
DEVICE=${DEVICE:-cuda}
USE_VCD=${USE_VCD:-1}
CD_ALPHA=${CD_ALPHA:-0.58}
CD_BETA=${CD_BETA:-0.05}
CD_NOISE_STEP=${CD_NOISE_STEP:-160}
INCLUDE_RAW=${INCLUDE_RAW:-1}
SEED=${SEED:-42}
MAX_EXAMPLES=${MAX_EXAMPLES:-0}
OUT_DIR=${OUT_DIR:-p1_repeat_runs}
KEEP_PREDS=${KEEP_PREDS:-0}
TEMPERATURE=${TEMPERATURE:-0.9}
TOP_P=${TOP_P:-0.9}

mkdir -p "${OUT_DIR}"

declare -a ACCS=()
declare -a TIMES=()

for ((i = 1; i <= RUNS; i++)); do
  echo "===== Run ${i} ====="
  pred_file="${OUT_DIR}/pred_run${i}.json"

  SECONDS=0
  if ! bash hw3_1.sh \
    "${ANN_JSON}" \
    "${IMAGES_ROOT}" \
    "${LLAVA_WEIGHT}" \
    "${pred_file}" \
    "${DEVICE}" \
    "${USE_VCD}" \
    "${CD_ALPHA}" \
    "${CD_BETA}" \
    "${CD_NOISE_STEP}" \
    "${INCLUDE_RAW}" \
    "${SEED}" \
    "${DETERMINISTIC}" \
    "${TEMPERATURE}" \
    "${TOP_P}"; then
    echo "[ERROR] hw3_1.sh failed on run ${i}" >&2
    exit 1
  fi
  runtime=${SECONDS}

  if [ ! -f "${pred_file}" ]; then
    echo "[ERROR] Prediction file not found for run ${i}: ${pred_file}" >&2
    exit 1
  fi

  eval_output=$(bash hw3_1_eval.sh "${ANN_JSON}" "${pred_file}" "${MAX_EXAMPLES}")
  echo "${eval_output}"
  acc_line=$(echo "${eval_output}" | grep -E "Accuracy:")
  acc_value=$(echo "${acc_line}" | awk '{print $(NF)}' | tr -d '%')
  if [ -z "${acc_value}" ]; then
    echo "[ERROR] Failed to parse accuracy for run ${i}" >&2
    exit 1
  fi
  ACCS+=("${acc_value}")
  TIMES+=("${runtime}")

  if [ "${KEEP_PREDS}" = "0" ]; then
    rm -f "${pred_file}"
  fi

  echo "[Run ${i}] Inference time: ${runtime}s"
done

sum=0
for acc in "${ACCS[@]}"; do
  sum=$(awk "BEGIN {print ${sum} + ${acc}}")
done

average=$(awk "BEGIN {print ${sum} / ${#ACCS[@]}}")

tsum=0
for t in "${TIMES[@]}"; do
  tsum=$(awk "BEGIN {print ${tsum} + ${t}}")
done
avg_time=$(awk "BEGIN {print ${tsum} / ${#TIMES[@]}}")

echo "===== Summary ====="
for idx in "${!ACCS[@]}"; do
  printf "Run %d: %.4f%% (time: %ds)\n" "$((idx + 1))" "${ACCS[idx]}" "${TIMES[idx]}"
done
printf "Average accuracy over %d runs: %.4f%%\n" "${#ACCS[@]}" "${average}"
printf "Average inference time: %.2fs\n" "${avg_time}"
