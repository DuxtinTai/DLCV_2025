#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fine-tune Control Residual Head (v4)
- SD 全凍結
- 控制分支: 小型 UNet encoder-decoder + skip connections
- 輸出用 ZeroConv(1x1) 產生 latent 空間 (C=4) 的 eps 殘差
- 訓練目標: MSE( eps_base + control_scale * r , eps_true )
"""
import os, argparse, random, json, numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ---------------- utils ----------------
def set_seed(s:int):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def parse_prompt_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        txt = f.read().strip()
    if not txt: return []
    try:
        data = json.loads(txt)
        if isinstance(data, dict) and "data" in data: data = data["data"]
        if isinstance(data, dict): data = [data]
    except Exception:
        data = [json.loads(l) for l in txt.splitlines() if l.strip()]
    return data

class CtrlDataset(Dataset):
    def __init__(self, json_path: str, img_root: str, size=256, aug=False):
        self.items = parse_prompt_json(json_path)
        self.root = img_root; self.size = size
        self.aug = aug

    def _resolve(self, rel):
        rel = rel.lstrip("/\\")
        cands = [os.path.join(self.root, rel)]
        if not rel.startswith(("source/","target/","images/","training","testing","test")):
            for sub in ["source","target","images","training","testing","test"]:
                cands.append(os.path.join(self.root, sub, rel))
        for p in cands:
            if os.path.exists(p): return p
        raise FileNotFoundError(rel)

    def _load_img(self, rel):
        p = self._resolve(rel)
        img = Image.open(p).convert("RGB").resize((self.size,self.size), Image.BICUBIC)
        return img

    def _to_tensor01(self, img):
        arr = (np.array(img).astype(np.float32)/255.0).transpose(2,0,1)
        return torch.from_numpy(arr)

    def _maybe_aug(self, src, tgt):
        if not self.aug: return src, tgt
        # 輕量級增強（與 torchvision 無關，避免相依）
        if random.random()<0.5:
            src = src.transpose(Image.FLIP_LEFT_RIGHT)
            tgt = tgt.transpose(Image.FLIP_LEFT_RIGHT)
        if random.random()<0.3:
            # 亮度/對比微調
            b = 0.9 + 0.2*random.random()
            c = 0.9 + 0.2*random.random()
            src = Image.fromarray(np.clip((np.array(src)*c + (b-1.)*128),0,255).astype(np.uint8))
        return src, tgt

    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        it = self.items[i]
        src_rel = it.get("source") or it.get("control") or it.get("cond")
        tgt_rel = it.get("target") or it.get("gt") or src_rel
        prompt  = it.get("prompt") or it.get("text") or ""

        src_img = self._load_img(src_rel)
        tgt_img = self._load_img(tgt_rel)
        src_img, tgt_img = self._maybe_aug(src_img, tgt_img)

        return self._to_tensor01(src_img), self._to_tensor01(tgt_img), prompt

# ---------------- SD helpers ----------------
def _try_import_course_sd():
    try:
        from omegaconf import OmegaConf; from ldm.util import instantiate_from_config
        return True
    except Exception:
        return False

def _load_course_sd_model(ckpt):
    from omegaconf import OmegaConf
    from ldm.util import instantiate_from_config
    cfg = "stable-diffusion/configs/stable-diffusion/v1-inference.yaml"
    conf = OmegaConf.load(cfg)
    pl_sd = torch.load(ckpt, map_location="cpu")
    if "state_dict" in pl_sd: pl_sd = pl_sd["state_dict"]
    model = instantiate_from_config(conf.model)
    model.load_state_dict(pl_sd, strict=False)
    print("[Info] Loaded SD base.")
    return model

# ---------------- Control branch (UNet-like) ----------------
class ZeroConv2d(nn.Conv2d):
    def __init__(self, in_ch, out_ch, k=1, s=1, p=0):
        super().__init__(in_ch, out_ch, k, s, p, bias=True)
        nn.init.zeros_(self.weight)
        if self.bias is not None: nn.init.zeros_(self.bias)

def conv_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(out_ch, out_ch, 3, padding=1),
        nn.SiLU()
    )

class ControlResidualUNet(nn.Module):
    """
    小型 UNet：
    enc: 3 -> mid//2 -> mid -> mid*2 -> mid*2 (兩次降采樣到 64x64)
    dec: 反捲積兩次回到 256x256，最終 ZeroConv -> 4ch，並 resize 到 (H/8, W/8)
    """
    def __init__(self, in_ch=3, mid=128):
        super().__init__()
        c1 = mid//2
        c2 = mid
        c3 = mid*2

        # encoder
        self.e1 = conv_block(in_ch, c1)                 # 256x256
        self.d1 = nn.Conv2d(c1, c1, 3, stride=2, padding=1)  # ->128x128
        self.e2 = conv_block(c1, c2)                    # 128x128
        self.d2 = nn.Conv2d(c2, c2, 3, stride=2, padding=1)  # ->64x64
        self.e3 = conv_block(c2, c3)                    # 64x64

        # decoder
        self.u1 = nn.ConvTranspose2d(c3, c2, 2, stride=2)    # ->128x128
        self.d4 = conv_block(c2 + c2, c2)                    # skip concat
        self.u2 = nn.ConvTranspose2d(c2, c1, 2, stride=2)    # ->256x256
        self.d5 = conv_block(c1 + c1, c1)

        self.head = ZeroConv2d(c1, 4, 1)

    def forward(self, cond_img, out_hw):
        # cond_img: (B,3,256,256) in [0,1]
        x1 = self.e1(cond_img)       # (B,c1,256,256)
        x  = self.d1(x1)             # (B,c1,128,128)
        x2 = self.e2(x)              # (B,c2,128,128)
        x  = self.d2(x2)             # (B,c2,64,64)
        x3 = self.e3(x)              # (B,c3,64,64)

        x  = self.u1(x3)             # ->128x128
        x  = torch.cat([x, x2], dim=1)
        x  = self.d4(x)
        x  = self.u2(x)              # ->256x256
        x  = torch.cat([x, x1], dim=1)
        x  = self.d5(x)

        r  = self.head(x)            # (B,4,256,256) 初始全 0
        r  = F.interpolate(r, size=out_hw, mode="bilinear", align_corners=False)  # -> (H/8,W/8)
        return r

# ---------------- diffusion schedule ----------------
def noise_schedule(T=1000):
    betas = np.linspace(1e-4, 0.02, T, dtype=np.float32)
    alphas = 1.0 - betas
    alphas_cumprod = np.cumprod(alphas, axis=0)
    return torch.from_numpy(betas), torch.from_numpy(alphas_cumprod)

# ---------------- train loop ----------------
def train_one_epoch(sd, ctrl, loader, opt, device, alphas_cum,
                    control_scale=1.0, reg=0.0):
    sd.eval(); ctrl.train()
    loss_sum, n = 0.0, 0
    for cond, gt, prompts in loader:
        cond = cond.to(device).float()
        gt   = gt.to(device).float()

        with torch.no_grad():
            z_enc = sd.encode_first_stage(gt*2-1)
            z = z_enc.sample() * 0.18215

        B,_,H8,W8 = z.shape
        t = torch.randint(0, alphas_cum.shape[0], (B,), device=device, dtype=torch.long)
        a = alphas_cum[t].view(B,1,1,1).to(device)
        eps = torch.randn_like(z)
        x_t = a.sqrt()*z + (1-a).sqrt()*eps

        with torch.no_grad():
            c = sd.get_learned_conditioning(list(prompts))
            eps_base = sd.apply_model(x_t, t, {"c_crossattn":[c]})

        r = ctrl(F.interpolate(cond,(256,256),mode="bilinear",align_corners=False),
                 out_hw=(H8,W8))
        eps_pred = eps_base + control_scale * r

        loss = F.mse_loss(eps_pred, eps)
        if reg > 0: loss = loss + reg * (r**2).mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        loss_sum += loss.item() * B; n += B
    return loss_sum / max(1,n)

# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_json", required=True)
    ap.add_argument("--img_dir", required=True)
    ap.add_argument("--teacher_pth", required=True)

    ap.add_argument("--epochs", type=int, default=70)
    ap.add_argument("--batch_size", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--control_scale", type=float, default=1.0)
    ap.add_argument("--control_reg", type=float, default=5e-5, help="L2 on residual")
    ap.add_argument("--mid", type=int, default=128, help="base channel width of control UNet")
    ap.add_argument("--aug", action="store_true", help="enable light data augmentation")

    ap.add_argument("--warmup_epochs", type=int, default=5, help="lr線性 warmup")
    ap.add_argument("--scale_warmup_epochs", type=int, default=10,
                    help="將 control_scale 從 0.5 線性提升到指定值")
    ap.add_argument("--save_path", type=str, default="p3_ctrlres_v4.pth")
    ap.add_argument("--seed", type=int, default=3407)
    args = ap.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert _try_import_course_sd(), "Please `pip install -e stable-diffusion` first."
    sd = _load_course_sd_model(args.teacher_pth).to(device).eval().float()
    for p in sd.parameters(): p.requires_grad_(False)

    # 關閉 checkpoint flags（避免課程版 SD 的內建 checkpoint 干擾）
    if hasattr(sd, "model") and hasattr(sd.model, "diffusion_model"):
        dm = sd.model.diffusion_model
        if hasattr(dm, "use_checkpoint"): dm.use_checkpoint = False
        for m in dm.modules():
            if hasattr(m, "checkpoint"): m.checkpoint = False

    ctrl = ControlResidualUNet(in_ch=3, mid=args.mid).to(device).float()

    ds = CtrlDataset(args.train_json, args.img_dir, size=256, aug=args.aug)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                    num_workers=4, pin_memory=True, drop_last=True)

    opt = torch.optim.AdamW(ctrl.parameters(), lr=args.lr, betas=(0.9,0.99),
                            weight_decay=args.weight_decay)
    # Cosine + linear warmup
    total_epochs = args.epochs
    def lr_lambda(epoch):
        if epoch < args.warmup_epochs:
            return (epoch + 1) / max(1, args.warmup_epochs)
        # cosine from warmup->end
        progress = (epoch - args.warmup_epochs) / max(1, total_epochs - args.warmup_epochs)
        return 0.5*(1 + np.cos(np.pi * np.clip(progress,0,1)))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)

    _, alphas_cum = noise_schedule(); alphas_cum = alphas_cum.to(device)

    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
    best = float("inf")
    for ep in range(1, total_epochs+1):
        # control_scale 的暖身（先弱控制，再增強控制）
        if args.scale_warmup_epochs > 0 and ep <= args.scale_warmup_epochs:
            cs = 0.5 + (args.control_scale - 0.5) * (ep / args.scale_warmup_epochs)
        else:
            cs = args.control_scale

        tr = train_one_epoch(sd, ctrl, dl, opt, device, alphas_cum,
                             control_scale=cs, reg=args.control_reg)
        sch.step()
        print(f"[Epoch {ep:03d}] train loss: {tr:.6f} | lr: {sch.get_last_lr()[0]:.6e} | control_scale:{cs:.3f}")

        if tr < best:
            best = tr
            torch.save(ctrl.state_dict(), args.save_path)
            print(f"[Save] {args.save_path} (best so far: {best:.6f})")

    torch.save(ctrl.state_dict(), args.save_path)
    print(f"[Done] saved to {args.save_path}")

if __name__ == "__main__":
    main()
