cp "/home/sttai/hw1_2/deeplab_checkpoints_focal_101/last.pth" "/home/sttai/hw1_2/deeplab_checkpoints_focal_101/best_record.pth"

python3 deeplab_inferencing_101.py \
    --data_dir "/home/sttai/data_2025/p2_data/validation/" \
    --save_dir "/home/sttai/hw1_2/deeplab_focal_101_best_output/" \
    --ckpt "/home/sttai/hw1_2/deeplab_checkpoints_focal_101/best_record.pth"

python3 "/home/sttai/dlcv-fall-2025-hw1-DUXTING-main/mean_iou_evaluate.py" -g "/home/sttai/data_2025/p2_data/validation" \
    -p "/home/sttai/hw1_2/deeplab_focal_101_best_output/"