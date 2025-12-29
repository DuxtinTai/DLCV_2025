# Visual Representation and Segmentation

## Problem
Learn strong image representations and segment objects with minimal supervision, then validate how well the learned features transfer to downstream tasks.

## Techniques
- Self-supervised representation learning with ViT (DINO-style)
- Transfer learning and fine-tuning
- Promptable segmentation (SAM-style) and mask post-processing
- Standard evaluation for classification and segmentation

## My Approach
- Fine-tuned pretrained backbones on target data and compared training recipes.
- Built a segmentation pipeline using promptable masks and lightweight post-processing.
- Logged runs and preserved checkpoints for reproducibility.

## Key Folders
- `dino` - self-supervised backbone experiments
- `hw1_1_fined_tuned` - fine-tuning runs
- `hw1_2` - segmentation experiments
- `submission` - final outputs and reports
