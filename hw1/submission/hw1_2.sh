#!/bin/bash

# TODO - run your inference Python3 code
# Usage: bash hw1_2.sh input_dir output_dir
# $1: testing images directory (with xxxx_sat.jpg)
# $2: output directory (save xxxx_mask.png)

INPUT_DIR=$1
OUTPUT_DIR=$2




# 指定 checkpoint 檔名，可以改成 best.pth 或 final.pth
CKPT="hw2_ckpt.pth"

python3 src/inference_p2.py --data_dir $INPUT_DIR --save_dir $OUTPUT_DIR --ckpt $CKPT