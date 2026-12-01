import os
import argparse
import torch
from torchvision.utils import save_image
from p1_train_v2 import ContextUnet, DDPM, set_seed
from p1_combine_models import CombinedDDPM

# =========================================================
#  Sampling function
# =========================================================
@torch.no_grad()
def sample_digits(combined, device, outdir, mode=1, n_each=50, guide_w=2.0):
    """
    使用 combined_ddpm.pth 生成影像。
    mode=1 → MNIST-M (偶數 digits)
    mode=2 → SVHN (奇數 digits)
    """
    combined.eval()
    os.makedirs(outdir, exist_ok=True)

    prefix = "mnistm" if mode == 1 else "svhn"

    # 決定要生成的 digits
    digits = [0, 2, 4, 6, 8] if mode == 1 else [1, 3, 5, 7, 9]

    for digit in digits:
        imgs = combined.sample(
            n_each, (3, 28, 28),
            device=device, mode=mode, guide_w=guide_w, label=digit
        )
        for i, img in enumerate(imgs, 1):
            single = (img.clamp(-1, 1) + 1) / 2
            save_image(single, os.path.join(outdir, f"{digit}_{i:03d}.png"))
        print(f"[Mode {mode}] digit {digit} done ({n_each} images).")

    print(f"[INFO] Sampling finished. Images saved in {outdir}.")



# =========================================================
#  Main
# =========================================================
def main(args):
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # --- 建立與 combine 檔案相同結構的模型 ---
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

    os.makedirs(args.outdir, exist_ok=True)

    #--- MNIST-M ---
    print("[INFO] Generating MNIST-M samples...")
    sample_digits(combined, device, os.path.join(args.outdir, "mnistm"),
                  mode=1, n_each=args.n_each, guide_w=args.scale)

    # --- SVHN ---
    print("[INFO] Generating SVHN samples...")
    sample_digits(combined, device, os.path.join(args.outdir, "svhn"),
                  mode=2, n_each=args.n_each, guide_w=args.scale)

    # os.makedirs(os.path.join(args.outdir, "mnistm"), exist_ok=True)
    # os.makedirs(os.path.join(args.outdir, "svhn"), exist_ok=True)

    print(f"[INFO] All done! Results in {args.outdir}/mnistm and {args.outdir}/svhn.")

# =========================================================
#  Entry
# =========================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="P1 Combined DDPM Inference")

    # 🔹 原本參數都保留
    parser.add_argument("--combine_ckpt", type=str, default="./combined_ddpm.pth",
                        help="Path to combined_ddpm.pth")
    parser.add_argument("--outdir", type=str, default="./p1_output_combine",
                        help="Output directory for generated images")
    parser.add_argument("--image_size", type=int, default=28,
                        help="Generated image size")
    parser.add_argument("--n_each", type=int, default=50,
                        help="Number of samples per digit")
    parser.add_argument("--timesteps", type=int, default=500,
                        help="Number of DDPM timesteps")
    parser.add_argument("--beta_max", type=float, default=0.02,
                        help="Maximum beta value")
    parser.add_argument("--use_cfg", action="store_true",  # placeholder 保留一致性
                        help="(Unused) for compatibility with old script")
    parser.add_argument("--scale", type=float, default=2.0,
                        help="Classifier-free guidance scale")

    args = parser.parse_args()
    main(args)
