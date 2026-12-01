# -*- coding: utf-8 -*-
"""
DLCV 2025 HW2-2 OFFICIAL: Deterministic DDIM Inference (η = 0)
- 50 steps, uniform schedule: 981 -> 961 -> ... -> 1
- betas from utils.beta_scheduler (TA's function)
- strict 1-based indexing for both alpha_bar and model timestep
- evaluate MSE/PSNR on 0..255 images (PNG)

Usage example:
  python3 src/p2_inference_official.py \
    --noise_dir ./hw2_data/face/noise/ \
    --save_dir ./p2_official \
    --ckpt ./hw2_data/face/UNet.pt \
    --eta 0.0 \
    --eval_gt ./hw2_data/face/gt/
"""

import os
import sys
import math
import argparse
from glob import glob
import numpy as np
from PIL import Image
import torch
from torchvision.utils import save_image

# import UNet.py / utils.py from project root
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from UNet import UNet
from utils import beta_scheduler  # TA's scheduler

# ------------------------- helpers -------------------------

def build_schedule_50():
    """Exactly 50 steps: 981, 961, ..., 1 (last must be 1)."""
    steps = list(range(981, 0, -20))
    steps[-1] = 1
    assert len(steps) == 50 and steps[0] == 981 and steps[-1] == 1
    return steps

def load_noises(noise_dir: str):
    files = sorted(glob(os.path.join(noise_dir, "*.pt")))
    pairs = []
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        if not (name.isdigit() and len(name) == 2):
            continue
        xT = torch.load(f, map_location="cpu")
        if xT.ndim == 3:  # C,H,W -> 1,C,H,W
            xT = xT.unsqueeze(0)
        pairs.append((name, xT))
    # 只取 00..09
    return pairs[:10]

def to_img01(x: torch.Tensor) -> torch.Tensor:
    # 模型輸出尺度為 [-1,1]，存 PNG 需轉 [0,1]
    x = x.clamp(-1, 1)
    return (x + 1) / 2

def save_img_tensor(x: torch.Tensor, path: str):
    save_image(to_img01(x), path)

def compute_mse_and_psnr(gt_path: str, pred_path: str):
    """Robust 0..255 MSE/PSNR，並保守處理大小寫/維度問題。"""
    gt = np.array(Image.open(gt_path).convert("RGB")).astype(np.float32)
    pd = np.array(Image.open(pred_path).convert("RGB")).astype(np.float32)

    if gt.shape != pd.shape:
        # 極少數環境若有尺寸偏差，resize 預測到 GT 尺寸
        pd = np.array(Image.fromarray(pd.astype(np.uint8)).resize(gt.shape[:2][::-1],
                                                                  resample=Image.BILINEAR)).astype(np.float32)

    # 若意外讀到 0..1 或 [-1,1]，自動轉 0..255
    if gt.max() <= 1.0 and pd.max() <= 1.0:
        gt *= 255.0; pd *= 255.0
    elif gt.max() <= 2.0 and pd.max() <= 2.0:
        gt = gt * 127.5 + 127.5
        pd = pd * 127.5 + 127.5

    mse = float(np.mean((gt - pd) ** 2))
    psnr = 100.0 if mse == 0 else 20 * math.log10(255.0 / math.sqrt(mse))
    return mse, psnr

# ------------------------- DDIM core (1-based indexing) -------------------------

@torch.no_grad()
def ddim_step(
    x_t: torch.Tensor,              # current latent
    t_idx: int,                     # current t (981..1)
    t_prev_idx: int,                # next t (t-20 .. 1 .. or 0 for terminal)
    acp: torch.Tensor,              # alpha_bar cumprod, len = T, 1-based read
    model: torch.nn.Module,
    eta: float = 0.0                # keep 0.0 for evaluation
):
    """
    Deterministic DDIM (η=0) with strict 1-based indexing:

      a_t    = acp[t-1]
      a_prev = 1.0 if t_prev==0 else acp[t_prev-1]
      t_model = t  (1-based integer timestep for UNet)

      x0   = (x_t - sqrt(1-a_t)*eps) / sqrt(a_t)
      x_{t-1} = sqrt(a_prev)*x0 + sqrt(1-a_prev - sigma^2)*eps + sigma*z
      sigma = eta * sqrt((1-a_prev)/(1-a_t)) * sqrt(1 - a_t/a_prev)
    """
    device, dtype = x_t.device, x_t.dtype

    # 1-based indexing for alpha_bar
    a_t   = acp[t_idx - 1].to(device=device, dtype=dtype)
    a_prv = (torch.tensor(1.0, device=device, dtype=dtype)
             if t_prev_idx == 0 else acp[t_prev_idx - 1].to(device=device, dtype=dtype))

    # model timestep: 1-based
    t_tensor = torch.full((x_t.size(0),), t_idx, device=device, dtype=torch.long)

    # predict eps and reconstruct x0 (stable division)
    eps = model(x_t, t_tensor)
    x0  = (x_t - torch.sqrt(1 - a_t) * eps) / (torch.sqrt(a_t) + 1e-12)
    x0  = x0.clamp(-1, 1)

    # noise term (η=0 by default)
    if eta <= 0:
        x_prev = torch.sqrt(a_prv) * x0 + torch.sqrt(1 - a_prv) * eps
        return x_prev

    # stochastic branch (for report experiments only)
    sigma_sq = eta**2 * ((1 - a_prv) / (1 - a_t + 1e-12)) * (1 - a_t / (a_prv + 1e-12))
    sigma_sq = torch.clamp(sigma_sq, min=0.0)
    sigma = torch.sqrt(sigma_sq)
    c = torch.sqrt(torch.clamp(1 - a_prv - sigma_sq, min=0.0))
    z = torch.randn_like(x_t)
    x_prev = torch.sqrt(a_prv) * x0 + c * eps + sigma * z
    return x_prev

# ------------------------- main -------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--noise_dir", required=True)
    parser.add_argument("--save_dir", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--eval_gt", type=str, default=None)

    parser.add_argument("--T", type=int, default=1000)
    parser.add_argument("--eta", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # betas & alpha_bar from TA's scheduler
    betas = beta_scheduler(args.T).float()
    acp = torch.cumprod(1 - betas, dim=0).to(device)  # alpha_bar[0..T-1]

    # model
    model = UNet()
    state = torch.load(args.ckpt, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        sd = {k.replace("module.", ""): v for k, v in state["state_dict"].items()}
    else:
        sd = state
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()

    # 50-step schedule (981 -> ... -> 1)
    schedule = build_schedule_50()

    # inference
    noises = load_noises(args.noise_dir)
    for name, xT in noises:
        x = xT.to(device).float()  # float32 is recommended
        for i, t in enumerate(schedule):
            t_prev = 0 if i == len(schedule) - 1 else schedule[i + 1]
            x = ddim_step(x, t, t_prev, acp, model, eta=args.eta)
        out_path = os.path.join(args.save_dir, f"{name}.png")
        save_img_tensor(x, out_path)
        print(f"[Saved] {out_path}")

    # evaluation (0..255)
    if args.eval_gt and os.path.isdir(args.eval_gt):
        mse_list, psnr_list = [], []
        for i in range(10):
            p = f"{i:02d}.png"
            gt_p = os.path.join(args.eval_gt, p)
            pd_p = os.path.join(args.save_dir, p)
            if os.path.exists(gt_p) and os.path.exists(pd_p):
                mse, psnr = compute_mse_and_psnr(gt_p, pd_p)
                mse_list.append(mse); psnr_list.append(psnr)
                print(f"{p}: MSE = {mse:.2f}, PSNR = {psnr:.2f} dB")
        if mse_list:
            print(f"Average MSE = {np.mean(mse_list):.2f}, Average PSNR = {np.mean(psnr_list):.2f} dB")

    print("[Done] OFFICIAL DDIM Inference.")
    

if __name__ == "__main__":
    main()
