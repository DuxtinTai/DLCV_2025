import os
import math
import json
import random
import argparse
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms

# =========================
# Reproducibility
# =========================
def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # 可選：對固定大小圖像有幫助
    torch.backends.cudnn.benchmark = True

# =========================
# 資料集工具：從路徑解析數字，並容錯 SVHN 的 "10"=0
# =========================
def parse_digit_from_path(path: str) -> int:
    folder = os.path.basename(os.path.dirname(path))
    d = None
    if folder.isdigit():
        d = int(folder)
    else:
        base = os.path.basename(path)
        head = "".join(ch for ch in base if ch.isdigit())
        if head:
            d = int(head[0])
    if d is None:
        return -1
    if d == 10:
        d = 0
    return d

class LabeledFolder(datasets.ImageFolder):
    """ImageFolder 但用實際『數字』(0..9)分類索引（從資料夾或檔名解析）"""
    def __init__(self, root: str, transform):
        super().__init__(root=root, transform=transform)
        self.indices_by_digit: List[List[int]] = [[] for _ in range(10)]
        for idx, (path, _) in enumerate(self.samples):
            d = parse_digit_from_path(path)
            if 0 <= d <= 9:
                self.indices_by_digit[d].append(idx)

        # 建立可用清單，避免某數字真的空
        self.available = [d for d in range(10) if len(self.indices_by_digit[d]) > 0]
        self.available_even = [d for d in self.available if d % 2 == 0] or self.available[:]
        self.available_odd  = [d for d in self.available if d % 2 == 1] or self.available[:]

    def get_image_by_digit(self, digit: int) -> Tuple[torch.Tensor, int]:
        bucket = self.indices_by_digit[digit]
        if not bucket:
            pool = self.available_even if digit % 2 == 0 else self.available_odd
            digit = random.choice(pool)
            bucket = self.indices_by_digit[digit]
        idx = random.choice(bucket)
        path, _ = self.samples[idx]
        img = self.loader(path)
        return self.transform(img), digit

class MixedDigitDataset(Dataset):
    """
    每次先決定 y∈{0..9}；偶數→MNIST-M；奇數→SVHN；取『同數字』的圖。
    若某數字在來源資料集中為空，會退化到同奇偶的其他可用數字，並回傳實際 digit。
    """
    def __init__(self, mnistm_dir: str, svhn_dir: str, image_size: int):
        tfm = transforms.Compose([
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize((0.5,)*3, (0.5,)*3),  # 統一到 [-1,1]
        ])
        self.mnistm = LabeledFolder(mnistm_dir, transform=tfm)
        self.svhn   = LabeledFolder(svhn_dir,   transform=tfm)

    def __len__(self):
        return 10_000_000  # 迭代長度交給 DataLoader 控制

    def __getitem__(self, _):
        y = random.randint(0, 9)
        if y % 2 == 0:
            x, actual = self.mnistm.get_image_by_digit(y)
        else:
            x, actual = self.svhn.get_image_by_digit(y)
        # 若因資料缺漏抽到其他數字，矯正 y
        if actual != y:
            y = actual
        return x, y

# =========================
# 時間步 Sinusoidal embedding
# =========================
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

# =========================
# 模型：簡化 UNet（殘差 + GroupNorm），以 (t_emb + y_emb) 注入條件
# =========================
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
        """
        num_classes=11：0..9 + 1 個 null label（給 CFG-drop 用；若不用 CFG，可設 10）
        """
        super().__init__()
        self.t_mlp = nn.Sequential(
            nn.Linear(128, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.y_emb = nn.Embedding(num_classes, cond_dim)

        self.in_conv = nn.Conv2d(img_ch, base, 3, padding=1)
        self.rb1 = ResBlock(base, base, cond_dim)
        self.down1 = nn.Conv2d(base, base*2, 4, stride=2, padding=1)  # 32->16
        self.rb2 = ResBlock(base*2, base*2, cond_dim)
        self.down2 = nn.Conv2d(base*2, base*4, 4, stride=2, padding=1)  # 16->8
        self.rb3 = ResBlock(base*4, base*4, cond_dim)

        self.mid = ResBlock(base*4, base*4, cond_dim)

        self.up1 = nn.ConvTranspose2d(base*4, base*2, 4, stride=2, padding=1)  # 8->16
        self.rb4 = ResBlock(base*2, base*2, cond_dim)
        self.up2 = nn.ConvTranspose2d(base*2, base, 4, stride=2, padding=1)    # 16->32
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
        return self.out_conv(h)  # 預測噪聲 εθ

# =========================
# DDPM：線性 beta、訓練 loss 與 q_sample
# =========================
class DDPM:
    def __init__(self, model, timesteps=1000, beta_min=1e-4, beta_max=0.01,
                 device="cuda", beta_schedule="linear"):
        self.model = model
        self.device = device
        self.T = timesteps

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


    def q_sample(self, x0, t, eps=None):
        if eps is None:
            eps = torch.randn_like(x0)
        a_bar = self.alpha_bars[t].view(-1, 1, 1, 1)
        return torch.sqrt(a_bar) * x0 + torch.sqrt(1 - a_bar) * eps, eps

    def loss(self, x0, t, y):
        x_t, eps = self.q_sample(x0, t)
        eps_pred = self.model(x_t, t, y)
        return F.mse_loss(eps_pred, eps)

# =========================
# Training loop（自動存 best.pth、train_log.csv）
# =========================
def main(args):
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Dataset / Loader
    dataset = MixedDigitDataset(args.mnistm_dir, args.svhn_dir, args.image_size)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.persistent_workers and args.num_workers > 0),
        prefetch_factor=(args.prefetch_factor if args.num_workers > 0 else None)
    )


    # Model / DDPM
    num_classes = 11 if args.p_drop > 0 else 10
    model = SimpleUNetCond(img_ch=3, base=args.base_channels,
                           cond_dim=args.cond_dim, num_classes=num_classes).to(device)
    ddpm = DDPM(model,
            timesteps=args.timesteps,
            beta_min=1e-4,
            beta_max=args.beta_max,
            device=device,
            beta_schedule=args.beta_schedule)


    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
                 if args.cosine_lr else None)

    os.makedirs(args.ckpt_dir, exist_ok=True)
    with open(os.path.join(args.ckpt_dir, "train_args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    log_path = os.path.join(args.ckpt_dir, "train_log.csv")
    if not os.path.exists(log_path):
        with open(log_path, "w") as f:
            f.write("epoch,steps,avg_loss,lr\n")

    best_loss = float("inf")
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss, running_count = 0.0, 0

        for x, y in loader:
            x = x.to(device)
            y = y.to(device).long()

            # CFG-drop：以 p_drop 機率把 label 置為 null_label (10)
            if args.p_drop > 0:
                null_label = 10
                mask = torch.rand_like(y.float()) < args.p_drop
                y = torch.where(mask, torch.full_like(y, null_label), y)

            t = torch.randint(0, args.timesteps, (x.size(0),), device=device).long()
            loss = ddpm.loss(x, t, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * x.size(0)
            running_count += x.size(0)
            global_step += 1

            if global_step % args.log_interval == 0:
                print(f"[Epoch {epoch}/{args.epochs}] step {global_step} | loss {loss.item():.4f}")

            if args.max_steps_per_epoch > 0 and (global_step % args.max_steps_per_epoch == 0):
                break  # debug/加速用

        avg_loss = running_loss / max(1, running_count)
        cur_lr = optimizer.param_groups[0]["lr"]
        print(f"📉 Epoch {epoch} | avg_loss={avg_loss:.6f} | lr={cur_lr:.6e}")
        with open(log_path, "a") as f:
            f.write(f"{epoch},{global_step},{avg_loss:.6f},{cur_lr:.6e}\n")

        # 依頻率存 epoch 權重
        if args.save_every <= 0 or (epoch % args.save_every == 0):
            ep_path = os.path.join(args.ckpt_dir, f"ddpm_epoch{epoch}.pth")
            torch.save(model.state_dict(), ep_path)
            print(f"💾 Saved: {ep_path}")

        # 更新 best
        if avg_loss < best_loss:
            best_loss = avg_loss
            best_path = os.path.join(args.ckpt_dir, "best.pth")
            torch.save(model.state_dict(), best_path)
            print(f"🏅 New best (avg_loss={best_loss:.6f}). Saved: {best_path}")

        if scheduler is not None:
            scheduler.step()

    print("✅ Training finished.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="P1 - Train Conditional DDPM (MNIST-M even / SVHN odd)")
    # data（小寫 digits）
    parser.add_argument("--mnistm_dir", type=str, required=True, help="e.g. ./hw2_data/digits/mnistm")
    parser.add_argument("--svhn_dir",   type=str, required=True, help="e.g. ./hw2_data/digits/svhn")
    parser.add_argument("--image_size", type=int, default=32)

    # model
    parser.add_argument("--base_channels", type=int, default=64)
    parser.add_argument("--cond_dim", type=int, default=256)

    # train
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--cosine_lr", action="store_true")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--prefetch_factor", type=int, default=2,
                        help="batches prefetched by each worker (num_workers>0)")
    parser.add_argument("--persistent_workers", action="store_true",
                        help="keep workers alive across epochs (num_workers>0)")
    parser.add_argument("--log_interval", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_steps_per_epoch", type=int, default=0)

    # diffusion
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--beta_max", type=float, default=0.01)
    parser.add_argument("--beta_schedule", type=str, default="linear",
                        choices=["linear", "cosine"],
                        help="schedule type for beta (linear or cosine)")


    # CFG-drop
    parser.add_argument("--p_drop", type=float, default=0.10)

    # ckpt
    parser.add_argument("--ckpt_dir", type=str, default="./p1_checkpoints")
    parser.add_argument("--save_every", type=int, default=5)


    args = parser.parse_args()
    main(args)
