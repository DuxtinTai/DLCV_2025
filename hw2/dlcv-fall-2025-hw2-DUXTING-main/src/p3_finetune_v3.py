#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fine-tune Control Residual Head for SD (ControlNet-style, ZeroConv on adapter only)
- SD 全凍結
- 控制分支: Normal encoder → ZeroConv(1x1) 輸出到 latent 空間 (C=4) 當作 eps 殘差
- 訓練目標: MSE( eps_base + control_scale * r , eps_true )
"""
import os, argparse, random, json, numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ---------- utils ----------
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
    def __init__(self, json_path: str, img_root: str, size=256):
        self.items = parse_prompt_json(json_path)
        self.root = img_root; self.size = size

    def _resolve(self, rel):
        rel = rel.lstrip("/\\")
        cands = [os.path.join(self.root, rel)]
        if not rel.startswith(("source/","target/","images/","training/")):
            for sub in ["source","target","images","training"]:
                cands.append(os.path.join(self.root, sub, rel))
        for p in cands:
            if os.path.exists(p): return p
        raise FileNotFoundError(rel)

    def _load_img(self, rel):
        p = self._resolve(rel)
        img = Image.open(p).convert("RGB").resize((self.size,self.size), Image.BICUBIC)
        arr = (np.array(img).astype(np.float32)/255.0).transpose(2,0,1)
        return torch.from_numpy(arr)

    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        it = self.items[i]
        src = it.get("source") or it.get("control") or it.get("cond")
        tgt = it.get("target") or it.get("gt") or src
        prompt = it.get("prompt") or it.get("text") or ""
        return self._load_img(src), self._load_img(tgt), prompt

# ---------- SD helpers ----------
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

# ---------- Control branch ----------
class ZeroConv2d(nn.Conv2d):
    def __init__(self, in_ch, out_ch, k=1, s=1, p=0):
        super().__init__(in_ch, out_ch, k, s, p)
        nn.init.zeros_(self.weight)
        if self.bias is not None: nn.init.zeros_(self.bias)

class ControlResidual(nn.Module):
    """
    Normal encoder 提取 control 特徵；最後用 ZeroConv 1x1 產生到 latent 空間 (C=4) 的 eps 殘差。
    初始輸出=0，不干擾 SD（正統 ZeroConv 角色）
    """
    def __init__(self, in_ch=3, mid=64):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(in_ch, mid, 3, padding=1), nn.SiLU(),
            nn.Conv2d(mid, mid, 3, stride=2, padding=1), nn.SiLU(),  # 128x128
            nn.Conv2d(mid, mid, 3, stride=2, padding=1), nn.SiLU(),  # 64x64
            nn.Conv2d(mid, mid, 3, padding=1), nn.SiLU()
        )
        # 對齊 latent 尺寸 (H/8,W/8)，最後用 ZeroConv 轉成 4ch 殘差
        self.to_latent = ZeroConv2d(mid, 4, 1)

    def forward(self, cond_img, out_hw):
        # cond_img: (B,3,256,256)
        x = self.enc(cond_img)                       # (B,mid,64,64)
        x = F.interpolate(x, size=out_hw, mode="bilinear", align_corners=False)
        r = self.to_latent(x)                        # (B,4,H/8,W/8) 初始全0
        return r

# ---------- diffusion schedule ----------
def noise_schedule(T=1000):
    betas = np.linspace(1e-4, 0.02, T, dtype=np.float32)
    alphas = 1.0 - betas
    alphas_cumprod = np.cumprod(alphas, axis=0)
    return torch.from_numpy(betas), torch.from_numpy(alphas_cumprod)

# ---------- train loop ----------
def train_one_epoch(sd, ctrl, loader, opt, device, alphas_cum, control_scale=1.0, reg=0.0):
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
            eps_base = sd.apply_model(x_t, t, {"c_crossattn":[c]})   # 不帶控制的基線輸出

        # 控制殘差（初始=0，不影響基線）
        r = ctrl(F.interpolate(cond, (256,256), mode="bilinear", align_corners=False),
                 out_hw=(H8,W8))
        eps_pred = eps_base + control_scale * r

        loss = F.mse_loss(eps_pred, eps)
        if reg > 0:
            loss = loss + reg * (r**2).mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        loss_sum += loss.item() * B; n += B
    return loss_sum / max(1,n)

# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_json", required=True)
    ap.add_argument("--img_dir", required=True)
    ap.add_argument("--teacher_pth", required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--control_scale", type=float, default=1.0)
    ap.add_argument("--control_reg", type=float, default=1e-4, help="L2 on residual")
    ap.add_argument("--save_path", type=str, default="p3_ctrlres.pth")
    ap.add_argument("--seed", type=int, default=3407)
    args = ap.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert _try_import_course_sd(), "Please `pip install -e stable-diffusion` first."
    sd = _load_course_sd_model(args.teacher_pth).to(device).eval().float()
    for p in sd.parameters(): p.requires_grad_(False)

    # 關閉可能的 checkpoint flags
    if hasattr(sd, "model") and hasattr(sd.model, "diffusion_model"):
        dm = sd.model.diffusion_model
        if hasattr(dm, "use_checkpoint"): dm.use_checkpoint = False
        for m in dm.modules():
            if hasattr(m, "checkpoint"): m.checkpoint = False

    ctrl = ControlResidual(in_ch=3, mid=64).to(device).float()

    ds = CtrlDataset(args.train_json, args.img_dir)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                    num_workers=4, pin_memory=True, drop_last=True)

    opt = torch.optim.AdamW(ctrl.parameters(), lr=args.lr, betas=(0.9,0.99), weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr*0.1)
    _, alphas_cum = noise_schedule(); alphas_cum = alphas_cum.to(device)

    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
    best = float("inf")
    for ep in range(1, args.epochs+1):
        tr = train_one_epoch(sd, ctrl, dl, opt, device, alphas_cum,
                             control_scale=args.control_scale, reg=args.control_reg)
        print(f"[Epoch {ep}] train loss: {tr:.6f} | lr: {sch.get_last_lr()[0]:.6e}")
        sch.step()
        if tr < best:
            best = tr
            torch.save(ctrl.state_dict(), args.save_path)
            print(f"[Save] {args.save_path} (best so far: {best:.6f})")

    torch.save(ctrl.state_dict(), args.save_path)
    print(f"[Done] saved to {args.save_path}")

if __name__ == "__main__":
    main()
