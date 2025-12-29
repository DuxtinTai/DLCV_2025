import os
import math
import json
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.utils import save_image

# ===== 與訓練一致的模型與 DDPM（就地定義，避免相依 Import 問題） =====

def sinusoidal_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    device = timesteps.device
    half = dim // 2
    t = timesteps.float()
    freqs = torch.exp(
        torch.arange(half, device=device, dtype=torch.float32)
        * -(math.log(10000.0) / max(1, half - 1))
    )
    args = t[:, None] * freqs[None, :]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if emb.shape[-1] < dim:
        emb = F.pad(emb, (0, 1), value=0.0)
    return emb

class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, cond_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.cond = nn.Linear(cond_dim, out_ch)

    def forward(self, x, cond_vec):
        h = self.norm1(x)
        h = F.silu(h)
        h = self.conv1(h)
        h = h + self.cond(cond_vec)[:, :, None, None]
        h = self.norm2(h)
        h = F.silu(h)
        h = self.conv2(h)
        return h + self.skip(x)

class SimpleUNetCond(nn.Module):
    def __init__(self, img_ch=3, base=64, cond_dim=256, num_classes=11):
        super().__init__()
        self.t_mlp = nn.Sequential(
            nn.Linear(128, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.y_emb = nn.Embedding(num_classes, cond_dim)

        self.in_conv = nn.Conv2d(img_ch, base, 3, padding=1)
        self.rb1 = ResBlock(base, base, cond_dim)
        self.down1 = nn.Conv2d(base, base*2, 4, stride=2, padding=1)
        self.rb2 = ResBlock(base*2, base*2, cond_dim)
        self.down2 = nn.Conv2d(base*2, base*4, 4, stride=2, padding=1)
        self.rb3 = ResBlock(base*4, base*4, cond_dim)
        self.mid = ResBlock(base*4, base*4, cond_dim)
        self.up1 = nn.ConvTranspose2d(base*4, base*2, 4, stride=2, padding=1)
        self.rb4 = ResBlock(base*2, base*2, cond_dim)
        self.up2 = nn.ConvTranspose2d(base*2, base, 4, stride=2, padding=1)
        self.rb5 = ResBlock(base, base, cond_dim)
        self.out_conv = nn.Conv2d(base, img_ch, 3, padding=1)

    def forward(self, x, t, y):
        t_emb = sinusoidal_embedding(t, 128)
        t_emb = self.t_mlp(t_emb)
        y_emb = self.y_emb(y)
        cond_vec = t_emb + y_emb

        h = self.in_conv(x)
        h = self.rb1(h, cond_vec)
        h = self.down1(h)
        h = self.rb2(h, cond_vec)
        h = self.down2(h)
        h = self.rb3(h, cond_vec)
        h = self.mid(h, cond_vec)
        h = self.up1(h)
        h = self.rb4(h, cond_vec)
        h = self.up2(h)
        h = self.rb5(h, cond_vec)
        return self.out_conv(h)

class DDPMCore:
    def __init__(self, timesteps=1000, beta_min=1e-4, beta_max=0.01,
                 device="cuda", beta_schedule="linear"):
        self.T = timesteps
        self.device = device

        if beta_schedule == "linear":
            self.betas = torch.linspace(beta_min, beta_max, timesteps, device=device)
        elif beta_schedule == "cosine":
            # cosine schedule from Nichol & Dhariwal 2021
            s = 0.008
            steps = timesteps + 1
            x = torch.linspace(0, timesteps, steps, device=device)
            alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            self.betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
            self.betas = torch.clip(self.betas, 0.0001, 0.9999)
        else:
            raise ValueError(f"Unknown beta_schedule: {beta_schedule}")

        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)


@torch.no_grad()
def sample_digits(model, core, device, outdir, n_each=50, image_size=32,
                  use_cfg=True, scale=5.0, save_reverse=False, reverse_every=200):
    model.eval()
    os.makedirs(os.path.join(outdir, "mnistm"), exist_ok=True)
    os.makedirs(os.path.join(outdir, "svhn"), exist_ok=True)

    for digit in range(10):
        for i in range(n_each):
            x = torch.randn(1, 3, image_size, image_size, device=device)
            y = torch.tensor([digit], device=device).long()
            y_null = torch.full_like(y, 10) if use_cfg else y

            dump_track = save_reverse and (i == 0) and (digit in [0, 1])
            dump_dir = None
            if dump_track:
                sub = "mnistm" if digit % 2 == 0 else "svhn"
                dump_dir = os.path.join(outdir, "reverse", f"{sub}_{digit}")
                os.makedirs(dump_dir, exist_ok=True)

            for t in reversed(range(core.T)):
                t_tensor = torch.tensor([t], device=device).long()
                beta_t = core.betas[t]
                alpha_t = core.alphas[t]
                alpha_bar_t = core.alpha_bars[t]

                if use_cfg:
                    eps_uncond = model(x, t_tensor, y_null)
                    eps_cond   = model(x, t_tensor, y)
                    eps_theta  = eps_uncond + scale * (eps_cond - eps_uncond)
                else:
                    eps_theta  = model(x, t_tensor, y)

                coef1 = 1.0 / torch.sqrt(alpha_t)
                coef2 = (1.0 - alpha_t) / torch.sqrt(1.0 - alpha_bar_t)
                if t > 0:
                    z = torch.randn_like(x)
                    sigma_t = torch.sqrt(beta_t)
                else:
                    z = 0
                    sigma_t = 0
                x = coef1 * (x - coef2 * eps_theta) + sigma_t * z

                if dump_track and (t % reverse_every == 0 or t == 0):
                    to_save = (x.clamp(-1, 1) + 1) / 2
                    save_image(to_save, os.path.join(dump_dir, f"t{t:04}.png"))

            subdir = "mnistm" if digit % 2 == 0 else "svhn"
            save_path = os.path.join(outdir, subdir, f"{digit}_{i+1:03}.png")
            img_to_save = (x.clamp(-1, 1) + 1) / 2  # [-1,1] -> [0,1]
            save_image(img_to_save, save_path)

        print(f"[Done] Digit {digit} → {subdir}/ (x{n_each})")

def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 從 train_args.json 對齊設定（若存在）
    base_channels = args.base_channels
    cond_dim = args.cond_dim
    num_classes = 11 if args.use_cfg else 10
    if args.ckpt_dir and os.path.exists(os.path.join(args.ckpt_dir, "train_args.json")):
        cfg = json.load(open(os.path.join(args.ckpt_dir, "train_args.json")))
        base_channels = cfg.get("base_channels", base_channels)
        cond_dim = cfg.get("cond_dim", cond_dim)
        if cfg.get("p_drop", 0.0) > 0:
            num_classes = 11
            args.use_cfg = True
        args.timesteps = cfg.get("timesteps", args.timesteps)
        args.beta_max = cfg.get("beta_max", args.beta_max)
        args.beta_schedule = cfg.get("beta_schedule", args.beta_schedule)

    # 建模並載入權重
    model = SimpleUNetCond(img_ch=3, base=base_channels, cond_dim=cond_dim, num_classes=num_classes).to(device)
    ckpt_path = args.ckpt if args.ckpt else os.path.join(args.ckpt_dir, "best.pth")
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    print(f"✅ Loaded checkpoint: {ckpt_path}")

    core = DDPMCore(timesteps=args.timesteps,
                beta_min=1e-4,
                beta_max=args.beta_max,
                device=device,
                beta_schedule=args.beta_schedule)


    os.makedirs(args.outdir, exist_ok=True)
    with open(os.path.join(args.outdir, "inference_args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    sample_digits(model, core, device, outdir=args.outdir, n_each=args.n_each,
                  image_size=args.image_size, use_cfg=args.use_cfg,
                  scale=args.scale, save_reverse=args.save_reverse,
                  reverse_every=args.reverse_every)
    print(f"🎉 Sampling finished. Saved to: {args.outdir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="P1 - Inference (DDPM + optional CFG)")
    parser.add_argument("--ckpt_dir", type=str, default="./p1_checkpoints",
                        help="若未提供 --ckpt，預設讀 <ckpt_dir>/best.pth")
    parser.add_argument("--ckpt", type=str, default="", help="直接指定 checkpoint 檔（覆蓋 ckpt_dir 預設）")
    parser.add_argument("--outdir", type=str, default="./p1_output")
    parser.add_argument("--image_size", type=int, default=32)
    parser.add_argument("--n_each", type=int, default=50, help="每個數字生成張數")
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--beta_max", type=float, default=0.01)
    parser.add_argument("--beta_schedule", type=str, default="linear",
                    choices=["linear", "cosine"],
                    help="schedule type for beta (linear or cosine)")


    # CFG 推論
    parser.add_argument("--use_cfg", action="store_true", help="啟用 Classifier-Free Guidance（若訓練有 p_drop，將自動啟用）")
    parser.add_argument("--scale", type=float, default=5.0, help="CFG scale，常用 3~7.5")

    # 可選：保存 reverse 過程
    parser.add_argument("--save_reverse", action="store_true", help="保存 digit 0/1 的反向過程影像")
    parser.add_argument("--reverse_every", type=int, default=200, help="每隔幾個 t 存一張中間圖")

    # 與訓練對齊（若沒 train_args.json 才用這裡的 fallback）
    parser.add_argument("--base_channels", type=int, default=64)
    parser.add_argument("--cond_dim", type=int, default=256)

    args = parser.parse_args()
    main(args)
