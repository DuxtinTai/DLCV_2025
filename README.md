# DLCV Learning Portfolio

This repository collects my computer vision projects and experiments. Each folder highlights a problem, the techniques I practiced, and the methods I designed to solve it.

## Read the projects

| Project | Overview | A concrete artifact |
| --- | --- | --- |
| Representation learning and segmentation | [HW1 notes](hw1/README.md) | [Submission report](hw1/hw1__r14943012.pdf) |
| Controllable image generation | [HW2 notes](hw2/README.md) | [Submission report](hw2/hw2__r14943012.pdf) |
| Vision–language reasoning | [HW3 notes](hw3/README.md) | [Submission report](hw3/hw3__r14943012.pdf) |
| 3D reconstruction and novel views | [HW4 notes](hw4/README.md) | [Submission report](hw4/hw4__r14943012.pdf) |
| Warehouse spatial intelligence | [Final project overview](final/README.md) | [Team methods](final/final-project-challenge-1-allinnvidia/README.md) · [Strategy comparison](final/final-project-challenge-1-allinnvidia/sttai/reports/strategy_ablation.md) |

For the warehouse experiments, read each score together with its split and prediction coverage. The [linear-baseline evaluation snapshot](final/final-project-challenge-1-allinnvidia/sttai/reports/eval_baseline_val_linear.md), for example, covers 1.27% of the validation set and reports separate scores for predicted examples and for missing predictions counted as wrong.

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
