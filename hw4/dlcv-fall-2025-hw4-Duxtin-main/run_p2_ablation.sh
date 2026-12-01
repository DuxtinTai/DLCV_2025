#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

DEFAULT_DATA_ROOT="${SCRIPT_DIR}/data/hw_4_2_data"
DEFAULT_EXP_ROOT="${SCRIPT_DIR}/output_p2_experiments"

usage() {
    echo "Usage: bash run_p2_ablation.sh <data_root> <experiments_output_root>" >&2
    exit 1
}

if [ "$#" -eq 0 ]; then
    echo "[run_p2_ablation] No args supplied, using defaults."
    DATA_ROOT="${DEFAULT_DATA_ROOT}"
    EXPERIMENT_ROOT="${DEFAULT_EXP_ROOT}"
elif [ "$#" -eq 2 ]; then
    DATA_ROOT="$1"
    EXPERIMENT_ROOT="$2"
else
    usage
fi

GT_DIR="${DATA_ROOT}/images"

if [ ! -d "${GT_DIR}" ]; then
    echo "Ground-truth directory ${GT_DIR} not found." >&2
    exit 1
fi

mkdir -p "${EXPERIMENT_ROOT}"
mkdir -p logs
LOG_FILE="logs/p2_ablation.log"

CONFIG_NAMES=(cfg_A cfg_B cfg_C)
LRS=(1e-2 5e-3 1e-2)
ITERS=(10000 15000 8000)
D_START=(2000 5000 1000)
D_EVERY=(500 500 250)
D_UNTIL=(8000 12000 6000)

for idx in "${!CONFIG_NAMES[@]}"; do
    NAME="${CONFIG_NAMES[$idx]}"
    LR="${LRS[$idx]}"
    ITER="${ITERS[$idx]}"
    DSTART="${D_START[$idx]}"
    DEVERY="${D_EVERY[$idx]}"
    DUNTIL="${D_UNTIL[$idx]}"

    RUN_ROOT="${EXPERIMENT_ROOT}/${NAME}"
    PREDS_DIR="${RUN_ROOT}/preds"
    WORKSPACE_DIR="${RUN_ROOT}/workspace"
    VIS_DIR="${RUN_ROOT}/vis"
    mkdir -p "${RUN_ROOT}"

    echo "===== Running ${NAME} ====="
    python3 p2_runner.py \
        --data_root "${DATA_ROOT}" \
        --output_dir "${PREDS_DIR}" \
        --workspace_root "${WORKSPACE_DIR}" \
        --run_name "${NAME}" \
        --learning_rate "${LR}" \
        --num_iterations "${ITER}" \
        --densify_start "${DSTART}" \
        --densify_every "${DEVERY}" \
        --densify_until "${DUNTIL}" \
        --n_views 3

    SUMMARY=$(python3 p2_eval.py \
        --gt_dir "${GT_DIR}" \
        --pred_dir "${PREDS_DIR}" \
        --vis_dir "${VIS_DIR}" \
        --vis_pairs 4 \
        --summary_only)

    LOG_LINE="[CONFIG] name=${NAME} lr=${LR} iters=${ITER} densify=(${DSTART},${DEVERY},${DUNTIL}) ${SUMMARY}"
    echo "${LOG_LINE}" | tee -a "${LOG_FILE}"
done

echo "Ablation finished. Logs saved to ${LOG_FILE}."
