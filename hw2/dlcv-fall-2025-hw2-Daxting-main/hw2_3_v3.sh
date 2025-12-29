#!/bin/bash

CUDA_VISIBLE_DEVICES=1 python3 -u src/p3_finetune_v3.py \
  --train_json ./hw2_data/fill50k/training/prompt.json \
  --img_dir    ./hw2_data/fill50k/training/ \
  --teacher_pth ./stable-diffusion/sd-v1-4.ckpt \
  --epochs 50 --batch_size 16 --lr 5e-3 \
  --control_scale 1.0 --control_reg 1e-4 \
  --save_path ./p3_ckpt/p3_v3_2_ckpt.pth \
  --seed 3407


REQ=24000    # �ݨD�� VRAM (MB)
INTERVAL=10 # �C�X���ˬd�@��
GPU=1       # �n�ʱ��� GPU index

while true; do
    FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | sed -n "$((GPU+1))p")
    echo "[INFO] GPU${GPU} Free VRAM: ${FREE} MB"
    if [ "$FREE" -ge "$REQ" ]; then
        echo "[INFO] GPU${GPU} VRAM �����A�Ұʵ{��..."
        CUDA_VISIBLE_DEVICES=0 python3 -u src/p3_inference_v3.py \
            --input_prompt ./hw2_data/fill50k/testing/prompt.json \
            --input_dir    ./hw2_data/fill50k/testing/source/ \
            --output_dir   ./p3_output_v3/ \
            --teacher_pth  ./stable-diffusion/sd-v1-4.ckpt \
            --control_ckpt ./p3_ckpt/p3_v3_ckpt.pth \
            --steps 28 --scale 6 --control_scale 1.2 --seed 42
            
        CUDA_VISIBLE_DEVICES=0 python3 -u src/p3_inference_v3.py \
            --input_prompt ./hw2_data/fill50k/testing/prompt.json \
            --input_dir    ./hw2_data/fill50k/testing/source/ \
            --output_dir   ./p3_output_v3_2/ \
            --teacher_pth  ./stable-diffusion/sd-v1-4.ckpt \
            --control_ckpt ./p3_ckpt/p3_v3_2_ckpt.pth \
            --steps 28 --scale 6 --control_scale 1.2 --seed 42

        CUDA_VISIBLE_DEVICES=0 python3 -u  src/p3_inference.py \
          --input_prompt ./hw2_data/fill50k/testing/prompt.json \
          --input_dir    ./hw2_data/fill50k/testing/source/ \
          --output_dir   ./p3_output_cosine/ \
          --teacher_pth  ./stable-diffusion/sd-v1-4.ckpt \
          --control_ckpt ./p3_ckpt/p3_cosine_ckpt.pth \
          --steps 28 --scale 6 --control_scale 1.2 --seed 42
        
        CUDA_VISIBLE_DEVICES=0 python3 -u  src/p3_inference.py \
          --input_prompt ./hw2_data/fill50k/testing/prompt.json \
          --input_dir    ./hw2_data/fill50k/testing/source/ \
          --output_dir   ./p3_output/ \
          --teacher_pth  ./stable-diffusion/sd-v1-4.ckpt \
          --control_ckpt ./p3_ckpt/p3_ckpt.pth \
          --steps 28 --scale 6 --control_scale 1.2 --seed 42
        break
    fi
    sleep $INTERVAL
done        

          