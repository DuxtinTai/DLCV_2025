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
#sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from UNet import UNet
from utils import beta_scheduler  # TA's scheduler

# =========================================
# Helper functions
# =========================================
def build_ddim_50_schedule():
    """TA's DDIM schedule (50 steps, 1-based index)."""
    return list(range(981, 0, -20))  # 981, 961, ..., 1

@torch.no_grad()
def ddim_sample_50(model, noise, alphas_bar, device):
    """
    Deterministic DDIM sampling (eta=0), 50-step schedule.
    x_{t-1} = sqrt(a_prev) * x0_pred + sqrt(1 - a_prev) * eps_theta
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

        sqrt_a_prev = torch.sqrt(a_prev)
        sqrt_one_a_prev = torch.sqrt(1 - a_prev)
        x = sqrt_a_prev * x0_pred + sqrt_one_a_prev * eps_theta

    return x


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


# =========================================
#  評分 (MSE & PSNR)
# =========================================
def compute_mse_psnr(gt, pred):
    gt = np.asarray(gt, dtype=np.float32)
    pred = np.asarray(pred, dtype=np.float32)
    mse = np.mean((gt - pred) ** 2)
    if mse == 0:
        psnr = 100
    else:
        psnr = 20 * math.log10(255.0 / math.sqrt(mse))
    return mse, psnr

def evaluate_results(gt_dir, pred_dir):
    gt_files = sorted(glob.glob(os.path.join(gt_dir, "*.png")))
    pred_files = sorted(glob.glob(os.path.join(pred_dir, "*.png")))
    assert len(gt_files) == len(pred_files), "Number of GT and Pred images must match!"

    total_mse, total_psnr = 0.0, 0.0
    print("\n[Evaluation Results]")
    for g, p in zip(gt_files, pred_files):
        gt_img = np.array(Image.open(g).convert("RGB"), dtype=np.float32)
        pred_img = np.array(Image.open(p).convert("RGB"), dtype=np.float32)
        if pred_img.shape != gt_img.shape:
            pred_img = np.array(Image.fromarray(pred_img.astype(np.uint8)).resize(gt_img.shape[:2][::-1]))
        mse, psnr = compute_mse_psnr(gt_img, pred_img)
        total_mse += mse
        total_psnr += psnr
        print(f"{os.path.basename(p)}: MSE={mse:.4f}, PSNR={psnr:.2f}")

    avg_mse = total_mse / len(gt_files)
    avg_psnr = total_psnr / len(gt_files)
    print(f"\nAverage MSE: {avg_mse:.4f}")
    print(f"Average PSNR: {avg_psnr:.2f}")
    return avg_mse


# =========================================
#  Main Inference
# =========================================
def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.output_folder, exist_ok=True)

    # 1) Load TA beta scheduler (對齊作業標準)
    betas = beta_scheduler(1000, 1e-4, 2e-2).to(device)
    alphas = 1.0 - betas
    alphas_bar = torch.cumprod(alphas, dim=0)

    # 2) Load pretrained UNet
    model = UNet().to(device)
    load_state_dict_flex(model, args.unet_model_path, device)
    print(f"[INFO] Loaded model from {args.unet_model_path}")

    # 3) Generate DDIM samples
    noise_files = sorted(glob.glob(os.path.join(args.noise_folder, "*.pt")))
    print(f"[INFO] Found {len(noise_files)} noise files in {args.noise_folder}")
    for i, nf in enumerate(noise_files):
        noise = torch.load(nf, map_location=device)
        if noise.dim() == 3:
            noise = noise.unsqueeze(0)
    
        with torch.no_grad():
            out = ddim_sample_50(model, noise, alphas_bar, device)
    
        # --------------------------------------------------
        # ������ Step 1. 將輸出轉換至 [0,1]
        # --------------------------------------------------
        out_img = (out.clamp(-1, 1) + 1) / 2  # 原始範圍 [-1,1] → [0,1]
    
        # --------------------------------------------------
        # ������ Step 2. 輕量亮度平衡 (normalize to [0,1] with mild contrast)
        # --------------------------------------------------
        # 只對每張圖做 min-max normalization，而非 z-score
        out_min = out_img.amin(dim=[1, 2, 3], keepdim=True)
        out_max = out_img.amax(dim=[1, 2, 3], keepdim=True)
        out_img = (out_img - out_min) / (out_max - out_min + 1e-8)
        
        # 再輕微調整亮度 (讓太亮/太暗的圖回中間)
        #out_img = torch.pow(out_img, 0.9)  # gamma <1 稍亮，>1 稍暗；可試 0.9~1.1
        #out_img = out_img.clamp(0, 1)

    
        # --------------------------------------------------
        # ������ Step 3. 儲存圖片
        # --------------------------------------------------
        
        save_path = os.path.join(args.output_folder, f"{i:02d}.png")
        save_image(out_img, save_path)
        print(f"[SAVE] {save_path}")

    #if args.gt_dir is given
    # 4) Evaluate MSE and PSNR
    # if args.gt_dir:
    #     avg_mse = evaluate_results(args.gt_dir, args.output_folder)
    #     if avg_mse < 20:
    #         print("\n✅ Great! Your MSE is below 20. (Passing threshold)")
    #     else:
    #         print("\n⚠️ MSE still above 20. Try adjusting schedule or eta if needed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--noise_folder", type=str, default="hw2_data/face/noise")
    parser.add_argument("--unet_model_path", type=str, default="hw2_data/face/UNet.pt")
    parser.add_argument("--output_folder", type=str, default="ddim_output")
    parser.add_argument("--gt_dir", type=str, default="hw2_data/face/gt")
    args = parser.parse_args()
    main(args)
    
