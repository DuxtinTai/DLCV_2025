#!/bin/bash

export PYTHONPATH=$PYTHONPATH:/home/sttai/hw2/dlcv-fall-2025-hw2-Daxting-main/sam2

JSON_PATH="hw2_data/fill50k/testing/prompt.json"
INPUT_DIR="hw2_data/fill50k/testing/source"
BASE_OUTPUT_DIR="/home/sttai/hw2/dlcv-fall-2025-hw2-Daxting-main/p3_output_official_test/"
CUDA_DEVICE=1
OUT_DIR="${BASE_OUTPUT_DIR}"
CUDA_VISIBLE_DEVICES=${CUDA_DEVICE} python3 -u grade_hw2_3.py \
    --json_path "${JSON_PATH}" \
    --input_dir "${INPUT_DIR}" \
    --output_dir "${OUT_DIR}" 

# for i in $(seq -w 1 100); do
#     OUT_DIR="${BASE_OUTPUT_DIR}/epoch_${i}_preview/"
    
#     if [ ! -d "${OUT_DIR}" ]; then
#         echo "[WARN] Skip ${OUT_DIR} (not found)"
#         continue
#     fi

#     echo "=========================================================="
#     echo "[INFO] Evaluating ${OUT_DIR}"
#     echo "=========================================================="

#     CUDA_VISIBLE_DEVICES=${CUDA_DEVICE} python3 -u grade_hw2_3.py \
#         --json_path "${JSON_PATH}" \
#         --input_dir "${INPUT_DIR}" \
#         --output_dir "${OUT_DIR}" 

#     echo "[INFO] Finished epoch_${i}_preview"
#     echo ""
# done













#!/bin/bash

#export PYTHONPATH=$PYTHONPATH:/home/sttai/hw2/dlcv-fall-2025-hw2-Daxting-main/sam2

#1.2G VRAM
  
#CUDA_VISIBLE_DEVICES=1 python3 -u grade_hw2_3.py \
#  --json_path hw2_data/fill50k/testing/prompt.json \
#  --input_dir hw2_data/fill50k/testing/source \
#  --output_dir "/home/sttai/hw2/dlcv-fall-2025-hw2-Daxting-main/p3_ckpt/epoch_001_preview/"





#--output_dir ./p3_output/
#--output_dir hw2_data/fill50k/testing/target/