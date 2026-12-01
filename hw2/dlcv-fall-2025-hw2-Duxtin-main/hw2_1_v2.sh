#!/bin/bash


# CUDA_VISIBLE_DEVICES=1 python3 -u  src/p1_train_v2.py \
#   --mnistm_dir ./hw2_data/digits/mnistm \
#   --svhn_dir   ./hw2_data/digits/svhn \
#   --domain mnistm \
#   --ckpt_dir ./p1_mnistm_ckpt \
#   --base_channels 256 \
#   --epochs 200 --batch_size 256 --lr 2e-4 \
#   --timesteps 500 --p_drop 0.2


# CUDA_VISIBLE_DEVICES=1 python3 -u  src/p1_train_v2.py \
#   --mnistm_dir ./hw2_data/digits/mnistm \
#   --svhn_dir   ./hw2_data/digits/svhn \
#   --domain svhn \
#   --ckpt_dir ./p1_svhn_ckpt \
#   --base_channels 128 \
#   --epochs 200 --batch_size 256 --lr 2e-4 \
#   --timesteps 500 --p_drop 0.2

# python3 -u  src/p1_combine_models.py


# python3 -u  src/p1_inference_v2.py \
#   --combine_ckpt ./combined_ddpm.pth \
#   --outdir ./p1_output \
#   --n_each 50 \
#   --scale 2.0 \
#   --beta_max 0.02


python3 -u  digit_classifier.py \
  --folder ./p1_out \
  --checkpoint Classifier.pth


