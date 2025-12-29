#!/bin/bash

# TODO - run your inference Python3 code

prompt=$1
input_dir=$2
output_dir=$3
model_teacher=$4

PYTHONPATH=$PYTHONPATH:./ControlNet \
python3 -u src/p3_inference_fp32.py \
  --input_prompt $prompt \
  --input_dir    $input_dir \
  --output_dir   $output_dir \
  --teacher_pth  $model_teacher \
  --control_ckpt p3_model.ckpt \
  --steps 30 --batch_size 4 \
  --scale 6 --control_scale 0.6 --seed 42 


# python3 -u src/p3_inference_official.py \
#   --input_prompt ./hw2_data/fill50k/testing/prompt.json \
#   --input_dir    ./hw2_data/fill50k/testing/source/ \
#   --output_dir   ./p3_output_official/ \
#   --teacher_pth  ./stable-diffusion/sd-v1-4.ckpt \
#   --control_ckpt ./p3_ckpt/official_train/lightning_logs/version_7/checkpoints/epoch=0-step=12474.ckpt \
#   --steps 30 --scale 7.5 --control_scale 1.0 --seed 42