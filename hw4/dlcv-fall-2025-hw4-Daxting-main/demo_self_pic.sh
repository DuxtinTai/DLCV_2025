#!/bin/bash
# Run DUSt3R demo on self_pic frames.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname "$0")" >/dev/null 2>&1 && pwd)"

MODEL_PATH="${1:-${SCRIPT_DIR}/dust3r/checkpoints/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth}"

echo "[Self Demo] Using model: $MODEL_PATH"
echo "[Self Demo] Images: self_pic/frame1.jpg, frame2.jpg, frame3.jpg"

CUDA_VISIBLE_DEVICES=1 CUDA_LAUNCH_BLOCKING=1 python3 "${SCRIPT_DIR}/tools/demo_self_pic.py" \
  --model_path "$MODEL_PATH" \
  --output_dir "${SCRIPT_DIR}/results/self_demo"
