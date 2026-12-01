PYTHONPATH=$PYTHONPATH:./ControlNet \
CUDA_VISIBLE_DEVICES=1 python3 -u src/p3_inference_official.py \
  --input_prompt ./hw2_data/fill50k/testing/prompt.json \
  --input_dir    ./hw2_data/fill50k/testing/source/ \
  --output_dir   ./p3_output_official_test/ \
  --teacher_pth  ./stable-diffusion/sd-v1-4.ckpt \
  --control_ckpt ./p3_ckpt/official_train/lightning_logs/version_7/checkpoints/epoch=0-step=12474.ckpt \
  --steps 30 --scale 7.5 --control_scale 1.0 --seed 42
