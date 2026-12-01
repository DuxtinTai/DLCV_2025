CUDA_VISIBLE_DEVICES=0 python3 -u src/p3_finetune_v4.py \
  --train_json ./hw2_data/fill50k/training/prompt.json \
  --img_dir    ./hw2_data/fill50k/training/ \
  --teacher_pth ./stable-diffusion/sd-v1-4.ckpt \
  --epochs 120 --batch_size 24 --lr 7e-4 \
  --control_scale 1.0 --control_reg 5e-5 \
  --mid 192 --aug \
  --warmup_epochs 5 --scale_warmup_epochs 10 \
  --save_path ./p3_ckpt/p3_v4_ckpt.pth \
  --seed 3407


CUDA_VISIBLE_DEVICES=0 python3 -u src/p3_inference_v4.py \
  --input_prompt ./hw2_data/fill50k/testing/prompt.json \
  --input_dir    ./hw2_data/fill50k/testing/source/ \
  --output_dir   ./p3_output_v4/ \
  --teacher_pth  ./stable-diffusion/sd-v1-4.ckpt \
  --control_ckpt ./p3_ckpt/p3_v4_ckpt.pth \
  --steps 28 --scale 6 --control_scale 1.0 --mid 192 --seed 42
