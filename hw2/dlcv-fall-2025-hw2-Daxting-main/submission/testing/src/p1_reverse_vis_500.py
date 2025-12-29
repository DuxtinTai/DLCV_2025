import os
import argparse
import torch
from torchvision.utils import save_image
from p1_train_v2 import ContextUnet, DDPM, set_seed
from p1_combine_models import CombinedDDPM


@torch.no_grad()
def visualize_reverse_process(combined, device, outdir, digit, mode, timesteps, guide_w=2.0):
    """
    根據題目要求：生成 digit 的反向過程圖 (t = 0,100,200,300,400,500)
    """
    combined.eval()
    os.makedirs(outdir, exist_ok=True)
    steps_to_save = [0, 100, 200, 300, 400, 500]

    # 根據 mode 選擇對應 domain 的 DDPM
    ddpm = combined.ddpm1 if mode == 1 else combined.ddpm2
    model = ddpm.model
    betas = ddpm.betas
    alphas = ddpm.alphas
    alphas_bar = ddpm.alphas_bar

    x = torch.randn(1, 3, 28, 28, device=device)
    results = {}

    # 設定固定 label 與無條件/有條件 mask
    c = torch.tensor([digit], device=device)
    mask_cond = torch.zeros_like(c)
    mask_null = torch.ones_like(c)

    for t in reversed(range(1, timesteps + 1)):
        t_tensor = torch.tensor([t - 1], device=device, dtype=torch.long)

        eps_cond = model(x, c, t_tensor, mask_cond)  # 有條件
        eps_uncond = model(x, c, t_tensor, mask_null)  # 無條件
        eps = (1 + guide_w) * eps_cond - guide_w * eps_uncond

        a = alphas[t - 1]
        ab = alphas_bar[t - 1]
        noise = torch.randn_like(x) if t > 1 else 0
        x = (1 / torch.sqrt(a)) * (x - ((1 - a) / torch.sqrt(1 - ab)) * eps) \
            + torch.sqrt(betas[t - 1]) * noise

        if t in steps_to_save:
            results[t] = (x.clamp(-1, 1) + 1) / 2

    results[0] = (x.clamp(-1, 1) + 1) / 2

    save_dir = os.path.join(outdir, f"digit_{digit}")
    os.makedirs(save_dir, exist_ok=True)
    for t in steps_to_save:
        save_image(results[t], os.path.join(save_dir, f"t{t:03d}.png"))

    print(f"[INFO] Reverse process for digit {digit} saved to {save_dir}")


def main(args):
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # --- 建立模型結構 ---
    ddpm1 = DDPM(
        ContextUnet(in_ch=3, n_feat=256, n_classes=10, T=args.timesteps),
        n_T=args.timesteps, device=device, betas=(1e-4, args.beta_max), drop_prob=0.0
    )
    ddpm2 = DDPM(
        ContextUnet(in_ch=3, n_feat=128, n_classes=10, T=args.timesteps),
        n_T=args.timesteps, device=device, betas=(1e-4, args.beta_max), drop_prob=0.0
    )
    combined = CombinedDDPM(ddpm1, ddpm2).to(device)
    combined.load_state_dict(torch.load(args.combine_ckpt, map_location=device))
    print(f"[INFO] Loaded combined model from {args.combine_ckpt}")

    # --- 只產生 digit 0 和 1 ---
    visualize_reverse_process(combined, device, args.outdir, digit=0, mode=1,
                              timesteps=args.timesteps, guide_w=args.scale)
    visualize_reverse_process(combined, device, args.outdir, digit=1, mode=2,
                              timesteps=args.timesteps, guide_w=args.scale)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reverse process visualization for digits 0 and 1")
    parser.add_argument("--combine_ckpt", type=str, default="./combined_ddpm.pth",
                        help="Path to combined_ddpm.pth")
    parser.add_argument("--outdir", type=str, default="./reverse_vis_output",
                        help="Output directory")
    parser.add_argument("--timesteps", type=int, default=500)
    parser.add_argument("--beta_max", type=float, default=0.02)
    parser.add_argument("--scale", type=float, default=2.0)
    args = parser.parse_args()
    main(args)
