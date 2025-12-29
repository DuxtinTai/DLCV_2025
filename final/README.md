# Warehouse Spatial Intelligence

## Problem
Interpret warehouse scenes and spatial relations from images and text, then answer or reason about queries grounded in the scene.

## Techniques
- Vision encoder + text encoder fusion (ResNet + DistilBERT)
- QLoRA fine-tuning for efficient adaptation
- Reasoning-oriented prompting (CoT-style)
- Multimodal evaluation and error analysis

## My Approach
- Built a strong baseline using ResNet features with a lightweight text encoder.
- Developed a QLoRA fine-tuned model with reasoning prompts and compared against the baseline.
- Curated experiments and documented outcomes for reproducibility.

## Key Folders
- `final-project-challenge-1-allinnvidia` - project code and reports
