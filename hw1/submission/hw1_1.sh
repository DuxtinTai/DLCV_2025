#!/bin/bash
# TODO - run your inference Python3 code
CSV_FILE=$1
IMG_DIR=$2
OUTPUT_CSV=$3

python3 src/inference_p1.py --csv_file $CSV_FILE --img_dir $IMG_DIR --output_csv $OUTPUT_CSV
