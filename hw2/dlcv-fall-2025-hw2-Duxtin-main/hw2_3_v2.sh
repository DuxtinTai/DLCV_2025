#!/bin/bash

# TODO - run your inference Python3 code

# 11 G
CUDA_VISIBLE_DEVICES=1 python3 -u  src/p3_finetune_v2.py \
  --train_json ./hw2_data/fill50k/training/prompt.json \
  --img_dir    ./hw2_data/fill50k/training/ \
  --teacher_pth ./stable-diffusion/sd-v1-4.ckpt \
  --epochs 30 --batch_size 8 --lr 3e-4 \
  --save_path  ./p3_ckpt/p3_cosine_zc_ckpt.pth --seed 3407 \
  --zero_conv

# 23.7 G
#CUDA_VISIBLE_DEVICES=0 python3 -u  src/p3_inference_v2.py \
#  --input_prompt ./hw2_data/fill50k/testing/prompt.json \
#  --input_dir    ./hw2_data/fill50k/testing/source/ \
#  --output_dir   ./p3_output_v2/ \
#  --teacher_pth  ./stable-diffusion/sd-v1-4.ckpt \
#  --control_ckpt ./p3_ckpt/p3_cosine_zc_ckpt.pth \
#  --steps 28 --scale 6 --control_scale 1.2 --seed 42 \
#  --zero_conv

