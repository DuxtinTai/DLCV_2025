import os, sys, glob, argparse
import torch
from torchvision.utils import save_image
import numpy as np
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from UNet import UNet
from utils import beta_scheduler  # TA's scheduler

# ------------------------------------------------------------
# DDIM 50-step schedule (TA 版)
# ------------------------------------------------------------
@torch.no_grad()
def build_ddim_50_schedule():
    steps = np.linspace(1000, 1, 50, dtype=int)
    return steps.tolist()

# ------------------------------------------------------------
# DDIM sampler (eta=0)
# ------------------------------------------------------------
@torch.no_grad()
def ddim_sample_50(model, noise, alphas_bar, device, eta=0.0):
    """
    DDIM sampling (50 steps) with correct eta variance handling
    x_{t-1}=√a_prev*x0 + √(1-a_prev-σ_t²)*eps + σ_t*z
    """
    model.eval()
    x = noise.to(device)
    schedule = build_ddim_50_schedule()

    for i, t_idx in enumerate(schedule):
        a_t = alphas_bar[t_idx - 1]
        t_prev = 0 if i == len(schedule) - 1 else schedule[i + 1]
        a_prev = torch.tensor(1.0, device=device) if t_prev == 0 else alphas_bar[t_prev - 1]

        t_tensor = torch.full((x.size(0),), t_idx, dtype=torch.long, device=device)
        eps_theta = model(x, t_tensor)

        sqrt_a_t = torch.sqrt(a_t)
        sqrt_one_a_t = torch.sqrt(1 - a_t)
        x0_pred = (x - sqrt_one_a_t * eps_theta) / sqrt_a_t

        sigma_t = eta * torch.sqrt((1 - a_prev) / (1 - a_t)) * torch.sqrt(1 - a_t / a_prev)
        z = torch.randn_like(x) if eta > 0 else 0
        coef_eps = torch.sqrt(torch.clamp(1 - a_prev - sigma_t**2, min=0.0))

        sqrt_a_prev = torch.sqrt(a_prev)
        x = sqrt_a_prev * x0_pred + coef_eps * eps_theta + sigma_t * z

    return x

# ------------------------------------------------------------
# 兼容 DataParallel checkpoint 載入
# ------------------------------------------------------------
def load_state_dict_flex(model, path, device):
    state = torch.load(path, map_location=device)
    sd = state.get("state_dict", state)
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    return model

# ------------------------------------------------------------
# 插值函式
# ------------------------------------------------------------
@torch.no_grad()
def slerp(alpha, x0, x1):
    x0_n = x0 / (x0.norm() + 1e-8)
    x1_n = x1 / (x1.norm() + 1e-8)
    dot = (x0_n * x1_n).sum()
    dot = torch.clamp(dot, -1.0, 1.0)
    theta = torch.acos(dot)
    sin_theta = torch.sin(theta)
    if sin_theta < 1e-6:
        return (1 - alpha) * x0 + alpha * x1
    a = torch.sin((1 - alpha) * theta) / sin_theta
    b = torch.sin(alpha * theta) / sin_theta
    return a * x0 + b * x1

@torch.no_grad()
def lerp(alpha, x0, x1):
    return (1 - alpha) * x0 + alpha * x1

# ------------------------------------------------------------
# 主程式
# ------------------------------------------------------------
def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.output_folder, exist_ok=True)

    # 1. scheduler
    betas = beta_scheduler(1000, 1e-4, 2e-2).to(device)
    alphas = 1.0 - betas
    alphas_bar = torch.cumprod(alphas, dim=0)

    # 2. 模型
    model = UNet().to(device)
    load_state_dict_flex(model, args.unet_model_path, device)
    print(f"[INFO] Loaded model from {args.unet_model_path}")

    # 3. 讀 noise 00, 01
    n0 = torch.load(os.path.join(args.noise_folder, "00.pt"), map_location=device)
    n1 = torch.load(os.path.join(args.noise_folder, "01.pt"), map_location=device)
    if n0.dim() == 3: n0 = n0.unsqueeze(0)
    if n1.dim() == 3: n1 = n1.unsqueeze(0)

    alphas_interp = np.linspace(0.0, 1.0, 11)

    # ---- (a) Slerp ----
    slerp_imgs = []
    for a in alphas_interp:
        z = slerp(torch.tensor(a, device=device), n0.clone(), n1.clone())
        out = ddim_sample_50(model, z, alphas_bar, device, eta=0.0)
        img = (out.clamp(-1, 1) + 1) / 2
        slerp_imgs.append(img)
    slerp_grid = torch.cat(slerp_imgs, dim=3)
    save_image(slerp_grid, os.path.join(args.output_folder, "slerp_interpolation_grid.png"))
    print("[SAVE] slerp_interpolation_grid.png")

    # ---- (b) Linear ----
    lerp_imgs = []
    for a in alphas_interp:
        z = lerp(torch.tensor(a, device=device), n0.clone(), n1.clone())
        out = ddim_sample_50(model, z, alphas_bar, device, eta=0.0)
        img = (out.clamp(-1, 1) + 1) / 2
        lerp_imgs.append(img)
    lerp_grid = torch.cat(lerp_imgs, dim=3)
    save_image(lerp_grid, os.path.join(args.output_folder, "linear_interpolation_grid.png"))
    print("[SAVE] linear_interpolation_grid.png")

    print("\n✅ Done. Put both grids in your report.")

# ------------------------------------------------------------
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--noise_folder", type=str, default="hw2_data/face/noise")
    p.add_argument("--unet_model_path", type=str, default="hw2_data/face/UNet.pt")
    p.add_argument("--output_folder", type=str, default="interpolation_output")
    main(p.parse_args())
