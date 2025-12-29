# -*- coding: utf-8 -*-
import os, sys, argparse, math
import numpy as np
from glob import glob
from PIL import Image, ImageOps
import torch

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from utils import beta_scheduler

def pil_read_rgb(path):
    # �h EXIF ��V�B�h alpha�A�Τ@ RGB
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    img = img.convert("RGB")
    return np.array(img)

def mse_np(a, b):
    a = a.astype(np.float32); b = b.astype(np.float32)
    return float(np.mean((a - b) ** 2))

def to_gray(img):
    # img: HxWx3, 0..255 float32
    r, g, b = img[...,0], img[...,1], img[...,2]
    return (0.299*r + 0.587*g + 0.114*b)[...,None]

def ensure_same_wh(a, b):
    # �p�G�ؤo���P�A�� b resize �� a ���ؤo
    if a.shape[:2] != b.shape[:2]:
        b_img = Image.fromarray(b.astype(np.uint8))
        b = np.array(b_img.resize((a.shape[1], a.shape[0]), resample=Image.BILINEAR)).astype(np.float32)
    return b

def report_img_stats(name, arr):
    print(f"  {name}: dtype={arr.dtype}, min={arr.min():.3f}, max={arr.max():.3f}, shape={arr.shape}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt_dir", required=True)
    ap.add_argument("--pred_dir", required=True)
    ap.add_argument("--noise_dir", required=True)
    ap.add_argument("--T", type=int, default=1000)
    ap.add_argument("--t_idx", type=int, default=981)
    args = ap.parse_args()

    names = sorted([os.path.splitext(os.path.basename(p))[0] for p in glob(os.path.join(args.gt_dir, "*.png"))])
    names = [n for n in names if n.isdigit() and len(n)==2][:10]

    betas = beta_scheduler(args.T).float()
    acp = torch.cumprod(1 - betas, dim=0)
    a_t = acp[args.t_idx - 1]  # 1-based

    mse_A, mse_B, mse_gray = [], [], []
    mse_latent = []

    for n in names:
        gt_p  = os.path.join(args.gt_dir,  f"{n}.png")
        pd_p  = os.path.join(args.pred_dir, f"{n}.png")
        nt_p  = os.path.join(args.noise_dir, f"{n}.pt")

        if not (os.path.exists(gt_p) and os.path.exists(pd_p) and os.path.exists(nt_p)):
            print(f"[Skip] missing file(s) for {n}")
            continue

        gt = pil_read_rgb(gt_p).astype(np.float32)
        pd = pil_read_rgb(pd_p).astype(np.float32)

        print(f"\n[{n}]")
        report_img_stats("gt", gt)
        report_img_stats("pd", pd)

        # �ؤo���
        pd = ensure_same_wh(gt, pd)

        # --- A) �����H 0..255 �Ŷ��� ---
        mA = mse_np(gt, pd)

        # --- B) �Ȱ�۰ʭץ��G�Y��̳̤j�� <= 1.0�A���� 0..1 �ݭn*255 ---
        gtB, pdB = gt.copy(), pd.copy()
        if gtB.max() <= 1.0 and pdB.max() <= 1.0:
            gtB *= 255.0; pdB *= 255.0
        elif gtB.max() <= 2.0 and pdB.max() <= 2.0:
            gtB = gtB * 127.5 + 127.5
            pdB = pdB * 127.5 + 127.5
        mB = mse_np(gtB, pdB)

        # --- C) ��Ƕ��᪺ MSE�]���C�ⰾ�v�T�^---
        ggt = to_gray(gtB); gpd = to_gray(pdB)
        mg = mse_np(ggt, gpd)

        print(f"  MSE_A(assume 0..255): {mA:.2f}")
        print(f"  MSE_B(auto-ranged):   {mB:.2f}")
        print(f"  MSE_GRAY(auto-rng):   {mg:.2f}")

        mse_A.append(mA); mse_B.append(mB); mse_gray.append(mg)

        # ---------- ��Ŷ��@�P���ˬd ----------
        # �� gt �� [-1,1]�A�� a_t �c�y�X�P noise ������ eps_hat�A���� x_t' �ûP noise/xx.pt ���
        gt01 = gtB / 255.0
        gt_m11 = (gt01 * 2.0) - 1.0  # [-1,1], 1x3xHxW
        gt_m11 = torch.from_numpy(gt_m11).permute(2,0,1).unsqueeze(0)  # (1,3,H,W)
        xT = torch.load(nt_p, map_location="cpu")
        if xT.ndim==3: xT = xT.unsqueeze(0)
        # eps_hat = (xT - sqrt(a_t)*x0) / sqrt(1-a_t)
        eps_hat = (xT - torch.sqrt(a_t) * gt_m11) / torch.sqrt(1 - a_t + 1e-12)
        xT_re = torch.sqrt(a_t) * gt_m11 + torch.sqrt(1 - a_t) * eps_hat
        ml = float(torch.mean((xT - xT_re) ** 2).item())
        print(f"  Latent consistency MSE @t={args.t_idx}: {ml:.6e}")
        mse_latent.append(ml)

    if mse_A:
        print("\n==== SUMMARY ====")
        print(f"Mean MSE_A(0..255): {np.mean(mse_A):.2f}")
        print(f"Mean MSE_B(auto):   {np.mean(mse_B):.2f}")
        print(f"Mean MSE_GRAY:      {np.mean(mse_gray):.2f}")
    if mse_latent:
        print(f"Mean Latent Consistency MSE: {np.mean(mse_latent):.6e}")

if __name__ == "__main__":
    main()
