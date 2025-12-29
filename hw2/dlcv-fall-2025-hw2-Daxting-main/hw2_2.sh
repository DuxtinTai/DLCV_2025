#!/bin/bash

# TODO - run your inference Python3 code
noise_dir=$1
output_dir=$2
model=$3

python3 -u src/p2_inference_v2.py \
  --noise_folder $noise_dir \
  --output_folder $output_dir \
  --unet_model_path $model \


# python3 -u src/p2_inference_v2.py \
#   --noise_folder ./hw2_data/face/noise/ \
#   --output_folder ./p2_output \
#   --unet_model_path ./hw2_data/face/UNet.pt \
#   --gt_dir ./hw2_data/face/GT/ > p2_1.log 2>&1 