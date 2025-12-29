#!/bin/bash

REQ=24000    # 需求的 VRAM (MB)
INTERVAL=10 # 每幾秒檢查一次
GPU=1       # 要監控的 GPU index

#tmux send-keys -t controlnew ""   C-m

while true; do
    FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | sed -n "$((GPU+1))p")
    echo "[INFO] GPU${GPU} Free VRAM: ${FREE} MB"
    if [ "$FREE" -ge "$REQ" ]; then
        echo "[INFO] GPU${GPU} VRAM 足夠，啟動程式..."
        CUDA_VISIBLE_DEVICES=0 python3 -u  src/p3_inference.py \
          --input_prompt ./hw2_data/fill50k/testing/prompt.json \
          --input_dir    ./hw2_data/fill50k/testing/source/ \
          --output_dir   ./p3_output/ \
          --teacher_pth  ./stable-diffusion/sd-v1-4.ckpt \
          --control_ckpt ./p3_ckpt/p3_cosine_ckpt.pth \
          --steps 28 --scale 6 --control_scale 1.2 --seed 42
          
        CUDA_VISIBLE_DEVICES=0 python3 -u  src/p3_inference_v2.py \
          --input_prompt ./hw2_data/fill50k/testing/prompt.json \
          --input_dir    ./hw2_data/fill50k/testing/source/ \
          --output_dir   ./p3_output_v2/ \
          --teacher_pth  ./stable-diffusion/sd-v1-4.ckpt \
          --control_ckpt ./p3_ckpt/p3_cosine_zc_ckpt.pth \
          --steps 28 --scale 6 --control_scale 1.2 --seed 42 \
          --zero_conv

        break
    fi
    sleep $INTERVAL
done        

          