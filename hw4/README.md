# 3D Scene Understanding and Novel View Synthesis

## Problem
Recover 3D structure and camera motion from images, then render novel views of a scene.

## Techniques
- Stereo matching and pose estimation (DUSt3R)
- 3D reconstruction pipelines
- 3D Gaussian Splatting (InstantSplat)
- Evaluation and input parsing scripts

## My Approach
- Modified inference scripts to support both wide-baseline pairs and interpolated sequences.
- Maintained separate environments for the two models to avoid dependency conflicts.
- Iterated on preprocessing and settings to stabilize metrics and renders.

## Key Folders
- `dlcv-fall-2025-hw4-DUXTING-main` - core code and experiments
- `submission` - final outputs and reports
