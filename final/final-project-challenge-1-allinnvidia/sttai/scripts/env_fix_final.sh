#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${CONDA_PREFIX:-}" ]]; then
  echo "Please activate the target conda environment before running this script." >&2
  exit 1
fi

echo "[env_fix_final] Using python: $(which python)"
python --version

echo "[env_fix_final] Installing PyTorch 2.3.1 CUDA wheels..."
pip install --upgrade --index-url https://download.pytorch.org/whl/cu121 \
  torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1

echo "[env_fix_final] Installing transformers 4.53.2..."
pip install --upgrade transformers==4.53.2

echo "[env_fix_final] Ensuring qwen-vl-utils helper is present..."
pip install --upgrade qwen-vl-utils==0.0.8

echo "[env_fix_final] Installing pycocotools (RLE utilities)..."
pip install --upgrade pycocotools

echo "[env_fix_final] Environment fix completed."
