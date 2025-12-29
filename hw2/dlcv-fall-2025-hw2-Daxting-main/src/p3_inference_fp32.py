#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ControlNet Fast Inference (DDIM + FP32 Stable Version)
------------------------------------------------------
✅ Features:
- Pure FP32 precision (no dtype mismatch)
- Use DDIM sampler (15 steps default → 10× faster)
- Enable TF32 on Ampere+ GPUs
- cudnn auto-tuning for optimal convolution kernel
- channels_last memory layout for faster conv
- Clamp + normalization for early checkpoints
- Decode only final image
- Auto release VRAM after each batch
- Fully compatible with DLCV HW2 Problem 3
"""

import os
import json
import argparse
import torch
import numpy as np
from tqdm import tqdm
from PIL import Image
from torchvision.utils import save_image

# --- import ControlNet modules ---
from cldm.model import create_model, load_state_dict
from share import disable_verbosity
disable_verbosity()


# ============================================================
#  Utilities
# ============================================================
def setup_torch():
    """Global Torch acceleration settings."""
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    torch.set_grad_enabled(False)
    torch.autograd.set_detect_anomaly(False)

    # Allow TensorFloat-32 for matmul & conv (Ampere+)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    torch.cuda.empty_cache()
    print("[Setup] Torch acceleration configured (FP32 + TF32 enabled).")


def read_json_list(path):
    """Read jsonl or json list file."""
    data = []
    with open(path, "r") as f:
        for line in f:
            item = json.loads(line.strip())
            data.append(item)
    return data


# ============================================================
#  Inference (DDIM + FP32 Stable)
# ============================================================
@torch.no_grad()
def main(args):
    setup_torch()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.output_dir, exist_ok=True)

    # 1️⃣ Load model
    print(f"[Info] Loading ControlNet config: {args.yaml_path}")
    model = create_model(args.yaml_path).to(device)
    model = model.to(memory_format=torch.channels_last)

    print(f"[Info] Loading ControlNet checkpoint: {args.control_ckpt}")
    state = torch.load(args.control_ckpt, map_location="cpu")
    if "state_dict" in state:
        state = state["state_dict"]
    state = {k: v for k, v in state.items() if "position_ids" not in k}
    model.load_state_dict(state, strict=False)
    model.eval()

    print("[Info] ✅ Running in FP32 mode (stable & safe).")

    # Disable torch.compile (einops bug)
    print("[Info] ⚠️ torch.compile() disabled for stability.")

    # 3️⃣ Load dataset
    dataset = read_json_list(args.input_prompt)
    torch.manual_seed(args.seed)
    total = len(dataset)

    # Control strength
    try:
        model.control_scales = [args.control_scale] * 13
    except Exception:
        pass

    # 4️⃣ Start inference
    for i in tqdm(range(0, total, args.batch_size),
                  desc="Generating",
                  total=(total + args.batch_size - 1) // args.batch_size):

        batch_items = dataset[i:i + args.batch_size]
        controls, prompts, out_paths = [], [], []

        for item in batch_items:
            src_path = os.path.join(args.input_dir, item["source"])
            prompt = item["prompt"]
            output_path = os.path.join(args.output_dir, item["target"])
            out_paths.append(output_path)
            prompts.append(prompt)

            control = Image.open(src_path).convert("RGB")
            control = np.array(control, dtype=np.float32) / 255.0
            control = torch.from_numpy(control).permute(2, 0, 1)
            controls.append(control)

        controls = torch.stack(controls, dim=0)
        controls = controls.to(device, dtype=torch.float32)
        controls = controls.contiguous(memory_format=torch.channels_last)

        cond = {
            "c_crossattn": [model.get_learned_conditioning(prompts)],
            "c_concat": [controls],
        }

        # Classifier-Free Guidance
        uc_full = None
        if args.scale and args.scale > 1.0:
            uc_cross = model.get_unconditional_conditioning(len(prompts))
            uc_full = {"c_concat": [controls], "c_crossattn": [uc_cross]}

        # ⚡ Run DDIM Sampling
        samples, _ = model.sample_log(
            cond=cond,
            batch_size=len(prompts),
            ddim=True,                   # Use DDIM path
            ddim_steps=args.steps,       # e.g., 15 or 20
            eta=0.0,                     # deterministic
            unconditional_guidance_scale=args.scale,
            unconditional_conditioning=uc_full
        )

        # 🚧 Clamp to avoid overflow (esp. early ckpt)
        samples = samples.clamp(-5, 5)

        # ✅ Decode final latent once
        x_samples = model.decode_first_stage(samples)

        # Normalize [0,1]
        x_samples = (x_samples.clamp(-1, 1) + 1.0) / 2.0
        x_samples = (x_samples - x_samples.min()) / (x_samples.max() - x_samples.min() + 1e-5)

        # 💾 Save
        for img, path in zip(x_samples, out_paths):
            save_image(img, path)

        # 🧹 Release cache
        torch.cuda.empty_cache()

    print(f"[Done] ✅ All images saved to: {args.output_dir}")


# ============================================================
#  Entry
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ControlNet Fast Inference (DDIM + FP32 Stable)")
    parser.add_argument("--input_prompt", type=str, required=True)
    parser.add_argument("--input_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--teacher_pth", type=str, required=True)
    parser.add_argument("--control_ckpt", type=str, required=True)
    parser.add_argument("--yaml_path", type=str, default="./ControlNet/models/cldm_v15.yaml")
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--scale", type=float, default=6.0)
    parser.add_argument("--control_scale", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=1)
    args = parser.parse_args()
    main(args)
