import os
import sys
import glob
import math
import argparse
import torch
import torch.nn.functional as F
from torchvision.utils import save_image
from PIL import Image
import numpy as np

# =========================================
# Import TA's model & scheduler
# =========================================
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from UNet import UNet
from utils import beta_scheduler  # TA's scheduler


# =========================================
# 1. DDIM sampling with configurable η
# =========================================
@torch.no_grad()
def build_ddim_50_schedule():
    """TA's DDIM schedule (50 steps, 1-based index)."""
    return list(range(981, 0, -20))  # 981, 961, ..., 1


@torch.no_grad()
def ddim_sample_50(model, noise, alphas_bar, device, eta=0.0):
    """
    DDIM sampling (50 steps) with proper variance when eta>0:
    x_{t-1} = sqrt(a_prev)*x0 + sqrt(1-a_prev-sigma^2)*eps + sigma*z
    """
    model.eval()
    x = noise.to(device)
    schedule = build_ddim_50_schedule()

    for i, t_idx in enumerate(schedule):
        a_t = alphas_bar[t_idx - 1]                             # \bar{alpha}_t
        t_prev = 0 if i == len(schedule) - 1 else schedule[i+1]
        a_prev = torch.tensor(1.0, device=device) if t_prev == 0 else alphas_bar[t_prev - 1]

        t_tensor = torch.full((x.size(0),), t_idx, dtype=torch.long, device=device)
        eps_theta = model(x, t_tensor)

        sqrt_a_t = torch.sqrt(a_t)
        sqrt_one_minus_a_t = torch.sqrt(1 - a_t)
        x0_pred = (x - sqrt_one_minus_a_t * eps_theta) / sqrt_a_t

        # eta 控制的隨機量
        sigma_t = eta * torch.sqrt((1 - a_prev) / (1 - a_t)) * torch.sqrt(1 - a_t / a_prev)
        z = torch.randn_like(x) if eta > 0 else 0

        # ★ 關鍵：eps 的係數要用 sqrt(1 - a_prev - sigma_t^2)
        coef_eps = torch.sqrt(torch.clamp(1 - a_prev - sigma_t**2, min=0.0))

        sqrt_a_prev = torch.sqrt(a_prev)
        x = sqrt_a_prev * x0_pred + coef_eps * eps_theta + sigma_t * z

    return x


# =========================================
# 2. 輔助函式
# =========================================
def load_state_dict_flex(model, path, device):
    """兼容 DataParallel 及 state_dict 格式"""
    state = torch.load(path, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        sd = state["state_dict"]
    elif isinstance(state, dict):
        sd = state
    else:
        sd = state
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    return model


def combine_rows(folder, out_path):
    """把四行結果（00~03）拼成一張圖"""
    rows = [Image.open(os.path.join(folder, f"{i:02d}_eta_grid.png")) for i in range(4)]
    widths, heights = zip(*(im.size for im in rows))
    grid = Image.new("RGB", (widths[0], sum(heights)))
    y_offset = 0
    for im in rows:
        grid.paste(im, (0, y_offset))
        y_offset += im.height
    grid.save(out_path)
    print(f"[GRID SAVED] {out_path}")


# =========================================
# 3. 主程式
# =========================================
def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.output_folder, exist_ok=True)

    # --- 1) Beta schedule ---
    betas = beta_scheduler(1000, 1e-4, 2e-2).to(device)
    alphas = 1.0 - betas
    alphas_bar = torch.cumprod(alphas, dim=0)

    # --- 2) Load pretrained UNet ---
    model = UNet().to(device)
    load_state_dict_flex(model, args.unet_model_path, device)
    print(f"[INFO] Loaded model from {args.unet_model_path}")

    # --- 3) Sampling experiment for η ∈ {0, 0.5, 1.0} ---
    noise_files = sorted(glob.glob(os.path.join(args.noise_folder, "*.pt")))
    print(f"[INFO] Found {len(noise_files)} noise files.")
    etas = [0.0, 0.25, 0.5, 0.75, 1.0]

    for i, nf in enumerate(noise_files[:4]):  # 只取 00.pt ~ 03.pt
        noise = torch.load(nf, map_location=device)
        if noise.dim() == 3:
            noise = noise.unsqueeze(0)

        row_imgs = []
        for eta in etas:
            out = ddim_sample_50(model, noise, alphas_bar, device, eta=eta)
            out_img = (out.clamp(-1, 1) + 1) / 2
            row_imgs.append(out_img)

        # 拼成一行 (3 個 η)
        row = torch.cat(row_imgs, dim=3)
        save_path = os.path.join(args.output_folder, f"{i:02d}_eta_grid.png")
        save_image(row, save_path)
        print(f"[SAVE] Noise {i:02d} η-grid saved.")

    # --- 4) Combine all rows into one big grid ---
    out_grid = os.path.join(args.output_folder, "eta_experiment_grid.png")
    combine_rows(args.output_folder, out_grid)
    print("\n✅ All done. You can include 'eta_experiment_grid.png' in your report.")


# =========================================
# 4. Entry
# =========================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--noise_folder", type=str, default="hw2_data/face/noise")
    parser.add_argument("--unet_model_path", type=str, default="hw2_data/face/UNet.pt")
    parser.add_argument("--output_folder", type=str, default="eta_experiment_output")
    args = parser.parse_args()
    main(args)
