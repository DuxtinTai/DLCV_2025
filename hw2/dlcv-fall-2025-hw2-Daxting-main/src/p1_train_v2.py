import os
import argparse
from tqdm import tqdm
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from torchvision.utils import save_image, make_grid
import csv
import random

# =========================================================
#  Utilities
# =========================================================
def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def cosine_beta_schedule(timesteps, s=0.008):
    steps = np.arange(timesteps + 1)
    alphas_cumprod = np.cos(((steps / timesteps) + s) / (1 + s) * np.pi / 2) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return np.clip(betas, 1e-5, 0.999)


def linear_beta_schedule(beta_start, beta_end, timesteps):
    return torch.linspace(beta_start, beta_end, timesteps)


# =========================================================
#  Dataset
# =========================================================
class ImageDataset(Dataset):
    def __init__(self, file_path, csv_path):
        self.img_paths = []
        self.labels = []
        self.transform = T.Compose([
            T.Resize((28, 28)),
            T.ToTensor(),
            T.Normalize((0.5,), (0.5,))  # 會自動 broadcast 到 3 通道
        ])
        with open(csv_path, "r", newline="") as f:
            reader = csv.reader(f)
            next(reader)
            for row in reader:
                name, label = row
                img_file = os.path.join(file_path, name)
                if os.path.exists(img_file):
                    self.img_paths.append(img_file)
                    self.labels.append(int(label))

        # 🔥 新增：資料側保險絲——把所有標籤矯正到 0..9
        import numpy as np
        labs = np.array(self.labels, dtype=int)
        minl, maxl = labs.min(), labs.max()
        print(f"[Dataset] label range BEFORE fix: {minl}..{maxl}")

        if minl >= 10 and maxl <= 19:
            # 很多同學會把第二個 domain 做成 10..19；這裡直接 -10
            self.labels = [int(l - 10) for l in labs]
            print("[Dataset] Detected labels 10..19 → remapped to 0..9 by -10.")
        else:
            # 其餘情況一律夾在 0..9（避免任何越界）
            self.labels = [int(max(0, min(9, l))) for l in labs]
            if (minl < 0) or (maxl > 9):
                print("[Dataset] Found out-of-range labels → clamped to [0,9].")

        labs = np.array(self.labels)
        print(f"[Dataset] label range AFTER  fix: {labs.min()}..{labs.max()}")

    def __getitem__(self, idx):
        img = Image.open(self.img_paths[idx]).convert("RGB")
        # 🔒 再保險一次（即使 CSV 有髒值也不會炸）
        lab = int(self.labels[idx])
        if lab < 0 or lab > 9:
            lab = max(0, min(9, lab))
        return self.transform(img), torch.tensor(lab, dtype=torch.long)


    def __len__(self):
        return len(self.img_paths)


# =========================================================
#  UNet backbone
# =========================================================
class ResidualConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, is_res=False):
        super().__init__()
        self.same_channels = in_ch == out_ch
        self.is_res = is_res
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, 1, 1),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 3, 1, 1),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

    def forward(self, x):
        if self.is_res:
            x1 = self.conv1(x)
            x2 = self.conv2(x1)
            out = x + x2 if self.same_channels else x1 + x2
            return out / 1.414
        else:
            return self.conv2(self.conv1(x))


class UnetDown(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.model = nn.Sequential(
            ResidualConvBlock(in_ch, out_ch),
            nn.MaxPool2d(2)
        )

    def forward(self, x):
        return self.model(x)


class UnetUp(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.model = nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, 2, 2),
            ResidualConvBlock(out_ch, out_ch),
            ResidualConvBlock(out_ch, out_ch)
        )

    def forward(self, x, skip):
        x = torch.cat((x, skip), dim=1)
        return self.model(x)


class EmbedFC(nn.Module):
    def __init__(self, input_dim, emb_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, emb_dim),
            nn.GELU(),
            nn.Linear(emb_dim, emb_dim),
        )

    def forward(self, x):
        x = x.view(-1, x.shape[-1])
        return self.model(x)


# =========================================================
#  Context UNet (with classifier-free dropout)
# =========================================================
class ContextUnet(nn.Module):
    def __init__(self, in_ch=3, n_feat=128, n_classes=10, T=500):
        super().__init__()
        self.in_ch = in_ch
        self.n_feat = n_feat
        self.n_classes = n_classes
        self.T = T

        self.init_conv = ResidualConvBlock(in_ch, n_feat, is_res=True)
        self.down1 = UnetDown(n_feat, n_feat)
        self.down2 = UnetDown(n_feat, 2 * n_feat)
        self.to_vec = nn.Sequential(nn.AvgPool2d(7), nn.GELU())

        self.timeembed1 = EmbedFC(1, 2 * n_feat)
        self.timeembed2 = EmbedFC(1, n_feat)
        self.contextembed1 = EmbedFC(n_classes, 2 * n_feat)
        self.contextembed2 = EmbedFC(n_classes, n_feat)

        self.up0 = nn.Sequential(
            nn.ConvTranspose2d(2 * n_feat, 2 * n_feat, 7, 7),
            nn.GroupNorm(8, 2 * n_feat),
            nn.ReLU()
        )
        self.up1 = UnetUp(4 * n_feat, n_feat)
        self.up2 = UnetUp(2 * n_feat, n_feat)
        self.out = nn.Sequential(
            nn.Conv2d(2 * n_feat, n_feat, 3, 1, 1),
            nn.GroupNorm(8, n_feat),
            nn.ReLU(),
            nn.Conv2d(n_feat, in_ch, 3, 1, 1)
        )

    def forward(self, x, c, t, context_mask):
        # 🔥 修正 1: 限制 label 範圍在 [0, n_classes-1]
        c = c.long().clamp(0, self.n_classes - 1)

        # 🔥 修正 2: 確保 context_mask 維度與 label 相容
        context_mask = context_mask.float().view(-1, 1)

        x = self.init_conv(x)
        d1 = self.down1(x)
        d2 = self.down2(d1)
        h = self.to_vec(d2)

        c = F.one_hot(c, num_classes=self.n_classes).float()
        context_mask = context_mask.repeat(1, self.n_classes)
        context_mask = -1 * (1 - context_mask)
        c = c * context_mask

        t = t.float().unsqueeze(1) / self.T  # 保證 [B,1]

        cemb1 = self.contextembed1(c).view(-1, self.n_feat * 2, 1, 1)
        temb1 = self.timeembed1(t).view(-1, self.n_feat * 2, 1, 1)
        cemb2 = self.contextembed2(c).view(-1, self.n_feat, 1, 1)
        temb2 = self.timeembed2(t).view(-1, self.n_feat, 1, 1)

        up1 = self.up0(h)
        up2 = self.up1(cemb1 * up1 + temb1, d2)
        up3 = self.up2(cemb2 * up2 + temb2, d1)
        out = self.out(torch.cat((up3, x), 1))
        return out


# =========================================================
#  DDPM core
# =========================================================
class DDPM(nn.Module):
    def __init__(self, model, n_T=500, device='cuda', betas=(1e-4, 0.02), drop_prob=0.2):
        super().__init__()
        self.model = model
        self.device = device
        self.n_T = n_T
        self.drop_prob = drop_prob
        self.loss_fn = nn.MSELoss()

        betas = linear_beta_schedule(betas[0], betas[1], n_T)
        self.register_buffer('betas', betas)
        self.register_buffer('alphas', 1. - betas)
        self.register_buffer('alphas_bar', torch.cumprod(1. - betas, dim=0))

    def forward(self, x0, c):
        # 🔥 確保 time index t 永遠合法 (0 ~ n_T-1)
        t = torch.randint(0, self.n_T, (x0.size(0),), device=self.device, dtype=torch.long)
        
        eps = torch.randn_like(x0)
        sqrtab = torch.sqrt(self.alphas_bar[t]).view(-1, 1, 1, 1)
        sqrtmab = torch.sqrt(1 - self.alphas_bar[t]).view(-1, 1, 1, 1)
        xt = sqrtab * x0 + sqrtmab * eps

        # 🔥 強制 c 在合法範圍內
        c = c.long().clamp(0, 9)

        # 🔥 確保 context_mask 是 float 且 shape 對應 c
        context_mask = torch.bernoulli(torch.ones_like(c, dtype=torch.float) * self.drop_prob).to(self.device)

        eps_pred = self.model(xt, c, t, context_mask)
        loss = self.loss_fn(eps, eps_pred)
        return loss


    @torch.no_grad()
    def sample(self, n_sample, size, guide_w=2.0, label=None):
        x = torch.randn(n_sample, *size, device=self.device)

        if label is not None:
            # ✅ 固定生成特定數字
            c_i = torch.full((n_sample,), label, device=self.device, dtype=torch.long)
        else:
            # 預設仍會生成 0~9
            c_i = torch.arange(0, 10, device=self.device).repeat_interleave(n_sample // 10 + 1)[:n_sample]

        null = torch.full_like(c_i, 0)
        for i in reversed(range(self.n_T)):
            t = torch.full((n_sample,), i + 1, device=self.device, dtype=torch.long)
            eps1 = self.model(x, c_i, t, torch.zeros_like(c_i))
            eps2 = self.model(x, c_i, t, torch.ones_like(c_i))
            eps = (1 + guide_w) * eps1 - guide_w * eps2
            a = self.alphas[i]
            ab = self.alphas_bar[i]
            noise = torch.randn_like(x) if i > 0 else 0
            x = (1 / torch.sqrt(a)) * (x - ((1 - a) / torch.sqrt(1 - ab)) * eps) + torch.sqrt(self.betas[i]) * noise
        return x


# =========================================================
#  Train
# =========================================================
def train(args):
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dataset_dir = args.mnistm_dir if args.domain == "mnistm" else args.svhn_dir
    csv_file = os.path.join(dataset_dir, "train.csv")
    data_dir = os.path.join(dataset_dir, "data")
    dataset = ImageDataset(data_dir, csv_file)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)

    model = ContextUnet(in_ch=3, n_feat=args.base_channels, n_classes=10, T=args.timesteps)
    ddpm = DDPM(model, n_T=args.timesteps, device=device, betas=(1e-4, 0.02), drop_prob=args.p_drop).to(device)
    optimizer = torch.optim.Adam(ddpm.parameters(), lr=args.lr)

    os.makedirs(args.ckpt_dir, exist_ok=True)
    print(f"[INFO] Training on {args.domain.upper()} for {args.epochs} epochs.")

    for ep in range(args.epochs):
        ddpm.train()
        loss_ema = None
        for x, c in tqdm(dataloader, desc=f"Epoch {ep}"):
            x, c = x.to(device), c.to(device)
            c = c.long().clamp(0, 9)  # ✅ 關鍵修正，確保 label 不越界
            optimizer.zero_grad()
            loss = ddpm(x, c)
            loss.backward()
            optimizer.step()
            loss_ema = loss.item() if loss_ema is None else 0.9 * loss_ema + 0.1 * loss.item()
            tqdm.write(f"loss: {loss_ema:.4f}")

        optimizer.param_groups[0]["lr"] = args.lr * (1 - ep / args.epochs)

        if ep % 10 == 0 or ep == args.epochs - 1:
            torch.save(ddpm.state_dict(), os.path.join(args.ckpt_dir, f"model_{ep}.pth"))
            print(f"[INFO] saved model_{ep}.pth")
            ddpm.eval()
            with torch.no_grad():
                imgs = ddpm.sample(40, (3, 28, 28))
                grid = make_grid((imgs + 1) / 2, nrow=10)
                save_image(grid, os.path.join(args.ckpt_dir, f"sample_ep{ep}.png"))
                print(f"[INFO] saved sample_ep{ep}.png")


# =========================================================
#  Entry
# =========================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mnistm_dir", type=str, required=True)
    parser.add_argument("--svhn_dir", type=str, required=True)
    parser.add_argument("--ckpt_dir", type=str, default="./p1_checkpoints")
    parser.add_argument("--domain", type=str, choices=["mnistm", "svhn"], default="mnistm")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--timesteps", type=int, default=500)
    parser.add_argument("--p_drop", type=float, default=0.2)
    parser.add_argument("--base_channels", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train(args)
