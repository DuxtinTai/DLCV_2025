# DLCV Learning Portfolio

This repository collects my computer vision projects and experiments. Each folder highlights a problem, the techniques I practiced, and the methods I designed to solve it.

## Project Map
- hw1 - Visual representation learning and promptable segmentation. Techniques: self-supervised ViT (DINO-style), transfer learning, SAM-style segmentation. Methods: fine-tuning, prompt/mask tuning, evaluation scripts.
- hw2 - Controllable image generation. Techniques: latent diffusion, guidance, ControlNet-style conditioning, CLIP alignment. Methods: conditioning pipelines, prompt/sampling sweeps, reproducible run scripts.
- hw3 - Vision-language reasoning and generation. Techniques: LLaVA-style models, contrastive decoding, LoRA, CLIP reranking. Methods: decoding strategy tuning, reranking, ablation logs.
- hw4 - 3D scene understanding and novel view synthesis. Techniques: stereo matching and pose estimation (DUSt3R), 3D Gaussian Splatting (InstantSplat). Methods: input handling, environment separation, evaluation scripts.
- final - Warehouse spatial intelligence. Techniques: CNN + text encoder baselines (ResNet + DistilBERT), QLoRA fine-tuning, reasoning prompts. Methods: baseline vs. LLM comparisons, structured inference pipelines.

## Learning Outcomes
- Improved at building reproducible training and inference pipelines.
- Practiced balancing visual fidelity, semantic alignment, and efficiency.
- Learned how to tune decoding, conditioning, and reranking for multimodal tasks.
