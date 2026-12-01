#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Inference script for ControlNet (official architecture version)
Compatible with DLCV HW2 Problem 3 evaluation format.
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

def read_json_list(path):
    """Read jsonl or json list file."""
    data = []
    with open(path, "r") as f:
        for line in f:
            item = json.loads(line.strip())
            data.append(item)
    return data


def load_image(path):
    """Load image and convert to torch tensor in [0,1]."""
    img = Image.open(path).convert("RGB")
    img = torch.from_numpy(np.array(img)).float() / 255.0
    img = img.permute(2, 0, 1).unsqueeze(0)  # (1,3,H,W)
    return img


# ============================================================
#  Inference
# ============================================================
import torch
import numpy as np
from PIL import Image

@torch.no_grad()
def main(args):
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"[Info] Loading ControlNet config: {args.yaml_path}")
    model = create_model(args.yaml_path).cuda()

    print(f"[Info] Loading ControlNet checkpoint: {args.control_ckpt}")
    state = torch.load(args.control_ckpt, map_location="cpu")
    if "state_dict" in state:
        state = state["state_dict"]
    state = {k: v for k, v in state.items() if "position_ids" not in k}
    model.load_state_dict(state, strict=False)

    model.cuda().eval()
    print("[Info] Model loaded successfully.")
    print(f"[Check] Has ddim_sampler? {hasattr(model, 'ddim_sampler')}")
    print(f"[Check] sample() defined in: {model.__class__.__module__}")
    dataset = read_json_list(args.input_prompt)
    torch.manual_seed(args.seed)

    batch_size = args.batch_size
    for i in tqdm(range(0, len(dataset), batch_size), desc="Generating"):
        batch = dataset[i:i+batch_size]

        # --- Collect batch controls and prompts ---
        controls, prompts, out_paths = [], [], []
        for item in batch:
            src_path = os.path.join(args.input_dir, item["source"])
            prompt = item["prompt"]
            output_path = os.path.join(args.output_dir, item["target"])
            out_paths.append(output_path)
            prompts.append(prompt)

            control = Image.open(src_path).convert("RGB")
            control = np.array(control) / 255.0
            control = torch.tensor(control, dtype=torch.float32).permute(2, 0, 1)
            controls.append(control)

        controls = torch.stack(controls, dim=0).cuda()  # (B,3,H,W)

        cond = {
            "c_crossattn": [torch.cat([model.get_learned_conditioning([p]) for p in prompts])],
            "c_concat": [controls]
        }


        # --- run inference ---
        with torch.no_grad():
            samples = model.sample(
                cond=cond,
                batch_size=len(prompts),
                ddim=True,                   # Use DDIM path
                ddim_steps=args.steps,
                eta=0.0,
                unconditional_guidance_scale=args.scale
    )


        x_samples = model.decode_first_stage(samples)
        x_samples = (x_samples.clamp(-1, 1) + 1.0) / 2.0

        # --- save each output individually ---
        for j, out_path in enumerate(out_paths):
            save_image(x_samples[j:j+1], out_path)

    print(f"[Done] All results saved to: {args.output_dir}")


# ============================================================
#  Entry
# ============================================================

if __name__ == "__main__":
    import numpy as np

    parser = argparse.ArgumentParser()
    parser.add_argument("--input_prompt", type=str, required=True)
    parser.add_argument("--input_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--teacher_pth", type=str, required=True)  # for compatibility, unused here
    parser.add_argument("--control_ckpt", type=str, required=True)
    parser.add_argument("--yaml_path", type=str, default="./ControlNet/models/cldm_v15.yaml")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--scale", type=float, default=7.5)
    parser.add_argument("--control_scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=2)

    args = parser.parse_args()
    main(args)
