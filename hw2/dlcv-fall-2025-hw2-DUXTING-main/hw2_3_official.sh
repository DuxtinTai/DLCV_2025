#!/bin/bash

# TODO - run your inference Python3 code

prompt="./control_images/prompt.json"
input_dir="./control_images"
output_dir="./control_images/output"
model_teacher="./stable-diffusion/sd-v1-4.ckpt"

PYTHONPATH=$PYTHONPATH:./ControlNet \
python3 -u src/p3_inference_fp32.py \
  --input_prompt $prompt \
  --input_dir    $input_dir \
  --output_dir   $output_dir \
  --teacher_pth  $model_teacher \
  --control_ckpt p3_model.ckpt \
  --steps 30 --batch_size 4 \
  --scale 6 --control_scale 0.6 --seed 42 

