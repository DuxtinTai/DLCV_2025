#!/bin/bash
# TODO - run your inference Python3 code
output_dir=$1

python3 -u  src/p1_inference_v2.py \
  --combine_ckpt ./combined_ddpm.pth \
  --outdir $output_dir \
  --n_each 50 \
  --scale 2.0 \
  --beta_max 0.02