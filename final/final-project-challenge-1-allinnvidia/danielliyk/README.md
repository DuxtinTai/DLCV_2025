# ResNet + DistilBERT — Inference & Training Quickstart

This repository provides an end-to-end pipeline for **vision + language** tasks using:
- **ResNet** for image feature extraction
- **DistilBERT** (optional) for text feature extraction

It includes scripts/models for:
- **Question Classifier**
- **MCQ (Multiple Choice)**
- **Count Prediction**
- **Distance Estimation** (Main / Small)

> All commands below assume you run them from the project root (the `danielliyk/` directory).

---

## Table of Contents
- [Requirements](#requirements)
- [Installation](#installation)
- [Checkpoints](#checkpoints)
- [Data Layout](#data-layout)
- [Run Inference](#run-inference)
- [Run Training](#run-training)
  - [Question Classifier](#question-classifier)
  - [MCQ (Multiple Choice)](#mcq-multiple-choice)
  - [Count Prediction](#count-prediction)
  - [Distance Estimation](#distance-estimation)
- [GPU Selection](#gpu-selection)
- [Notes](#notes)
- [Troubleshooting](#troubleshooting)

---

## Requirements
- **Python 3.10** recommended
- **CUDA-capable PyTorch** recommended (for faster training/inference)

### Python dependencies
Install dependencies with:
```bash
pip install torch torchvision transformers pillow numpy gdown pycocotools
```

---

## Installation
1. Clone the repo and enter the directory:
```bash
git clone <YOUR_REPO_URL>.git
cd danielliyk
```

2. Install dependencies:
```bash
pip install torch torchvision transformers pillow numpy gdown pycocotools
```

---

## Checkpoints
Inference requires downloading the pretrained checkpoints into the `ckpt/` directory.

Required checkpoint files:
- `ckpt/question_classifier_attn_full.pt`
- `ckpt/mcq_resnet.pt`
- `ckpt/count_resnet.pt`
- `ckpt/distance_main.best.pt`
- `ckpt/distance_small.best.pt`

Download using the provided script (requires `gdown`):
```bash
bash download_ckpt.sh
```

After download, your folder should look like:
```text
ckpt/
  question_classifier_attn_full.pt
  mcq_resnet.pt
  count_resnet.pt
  distance_main.best.pt
  distance_small.best.pt
```

---

## Data Layout
You will need to point the scripts to your dataset paths. Common inputs:
- `IMG_ROOT`: root folder containing RGB images
- `DEPTH_ROOT`: root folder containing depth images (if used by the model/task)
- `INPUT_JSON`: input dataset JSON (questions/annotations)
- `OUTPUT_JSON`: where predictions will be written

You can set these via:
- command-line flags (recommended), or
- environment variables (if your scripts support them)

---

## Run Inference

### Option A: Run with defaults
```bash
bash run_inference.sh
```

### Option B: Override paths via flags
```bash
bash run_inference.sh \
  --input_json my.json \
  --output_json preds.json \
  --img_root data/images \
  --depth_root data/depths
```

**Output**
- Predictions are written as JSON to the path specified by `--output_json`.

---

## Run Training

> Important: If you run Python modules from the repo root, include `PYTHONPATH=.` so modules resolve correctly.

Replace all `path/to/...` placeholders with your dataset paths (e.g., `DLCV_Final1/train.json`).

---

### Question Classifier
```bash
python -m models.question_classifier \
  --train_json path/to/train.json \
  --val_json path/to/val.json \
  --save_path ckpt/question_classifier_attn.pt \
  --model attention \
  --vocab_size 8000 \
  --embed_dim 256 \
  --epochs 5 \
  --batch_size 128 \
  --max_seq_len 128
```

---

### MCQ (Multiple Choice)
```bash
PYTHONPATH=. python -m models.mcq_resnet \
  --train_json path/to/train.json \
  --val_json path/to/val.json \
  --image_root path/to/train/images \
  --depth_root path/to/train/depths \
  --val_image_root path/to/val/images \
  --val_depth_root path/to/val/depths \
  --epochs 10 \
  --batch_size 32 \
  --lr 5e-5 \
  --use_bert_text \
  --bert_model_name distilbert-base-uncased
```

---

### Count Prediction
```bash
PYTHONPATH=. python -m models.count_resnet \
  --train_json path/to/train.json \
  --val_json path/to/val.json \
  --image_root path/to/train/images \
  --val_image_root path/to/val/images \
  --output ckpt/count_resnet.pt \
  --epochs 30 \
  --batch_size 32 \
  --lr 3e-5 \
  --max_buffers 6 \
  --max_pallets 12 \
  --img_size 224 \
  --bert_model_name distilbert-base-uncased
```

---

### Distance Estimation

#### Main Model
```bash
python -m models.distance_resnet \
  --train_json path/to/train.json \
  --val_json path/to/val.json \
  --image_root path/to/train/images \
  --val_image_root path/to/val/images \
  --output models/distance_main.pt \
  --epochs 30 \
  --batch_size 32 \
  --lr 1e-4 \
  --img_size 224 \
  --device cuda
```

#### Small Model (distance < 3.0)
```bash
python -m models.distance_resnet \
  --train_json path/to/train.json \
  --val_json path/to/val.json \
  --image_root path/to/train/images \
  --val_image_root path/to/val/images \
  --output models/distance_small.pt \
  --max_distance_small 3.0 \
  --epochs 60 \
  --batch_size 32 \
  --lr 1e-4 \
  --img_size 224 \
  --device cuda
```

---

## GPU Selection
Use `CUDA_VISIBLE_DEVICES` to select GPUs before running commands:

```bash
CUDA_VISIBLE_DEVICES=0 bash run_inference.sh
```

```bash
CUDA_VISIBLE_DEVICES=1 python -m models.distance_resnet ...
```

---

## Notes
- Predictions are written as JSON to your requested output path.
- All operations are expected to be executed under the `danielliyk/` directory.
- If you hit import errors like `ModuleNotFoundError: models...`, run with:
  ```bash
  PYTHONPATH=. python -m <module> ...
  ```

---

## Troubleshooting

### 1) `gdown: command not found`
Install `gdown`:
```bash
pip install gdown
```

### 2) `ModuleNotFoundError` for local modules
Run from the repo root and set:
```bash
PYTHONPATH=.
```

### 3) CUDA not detected / running on CPU
- Ensure CUDA drivers are installed and PyTorch has CUDA support.
- Check:
```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.__version__)"
```

### 4) Out of memory (OOM)
- Reduce `--batch_size`
- Reduce `--img_size` (if supported)
- Use a smaller GPU or select a different GPU with `CUDA_VISIBLE_DEVICES`

---
## License
This project is created and maintained by danielliyk. All rights reserved.
