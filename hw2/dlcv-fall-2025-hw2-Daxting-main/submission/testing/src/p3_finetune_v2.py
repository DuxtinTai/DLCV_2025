#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
P3 Fine-tune ControlNet – with Cosine LR scheduler + ZeroConv option
"""
import os, argparse, random, json, numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ---------------- disable SD checkpoint ----------------
def disable_sd_checkpoints_runtime():
    try:
        import ldm.modules.diffusionmodules.util as util_mod
        def _no_ckpt_func(func, inputs, params=None, flag=False):
            return func(*inputs)
        util_mod.checkpoint = _no_ckpt_func
        class _DummyCF:
            @staticmethod
            def apply(run_function, length, *args):
                inputs = args[:length]
                return run_function(*inputs)
        util_mod.CheckpointFunction = _DummyCF
        try:
            import ldm.modules.attention as attn_mod
            attn_mod.checkpoint = _no_ckpt_func
        except Exception:
            pass
        print("[Info] SD checkpoint disabled.")
    except Exception as e:
        print(f"[Warn] Failed to disable SD checkpoint: {e}")

disable_sd_checkpoints_runtime()

# ---------------- load SD helpers ----------------
from p3_inference_v2 import TinyControlNet, _try_import_course_sd, _load_course_sd_model

# ---------------- utils ----------------
def set_seed(s:int):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)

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

# ---------------- dataset ----------------
class CtrlDataset(Dataset):
    def __init__(self, json_path: str, img_root: str, size=256):
        self.items = parse_prompt_json(json_path)
        self.root = img_root; self.size = size

    def _resolve_path(self, rel):
        rel = rel.lstrip("/\\")
        cands = []
        if os.path.isabs(rel):
            cands.append(rel)
        else:
            cands.append(os.path.join(self.root, rel))
            has_sub = rel.startswith(("source/","target/","images/","training/"))
            if not has_sub:
                for sub in ["source","target","images","training"]:
                    cands.append(os.path.join(self.root, sub, rel))
        for p in cands:
            if os.path.exists(p): return p
        raise FileNotFoundError(f"[CtrlDataset] image not found: {rel}\nTried:\n  " + "\n  ".join(cands))

    from PIL import Image, ImageFile
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    
    def _load_img(self, p):
        try:
            img = Image.open(p).convert("RGB").resize((self.size,self.size), Image.BICUBIC)
        except Exception as e:
            print(f"[Warning] Skipped broken image: {p} ({e})")
            img = Image.new("RGB", (self.size, self.size), (0, 0, 0))
        return img


    def __len__(self): return len(self.items)
    def __getitem__(self, idx):
        it = self.items[idx]
        src = it.get("source") or it.get("control") or it.get("cond")
        tgt = it.get("target") or it.get("gt") or src
        prompt = it.get("prompt") or it.get("text") or ""
        return self._load_img(src), self._load_img(tgt), prompt

# ---------------- diffusion schedule ----------------
def noise_schedule(T=1000):
    betas = np.linspace(1e-4, 0.02, T, dtype=np.float32)
    alphas = 1.0 - betas
    alphas_cumprod = np.cumprod(alphas, axis=0)
    return torch.from_numpy(betas), torch.from_numpy(alphas_cumprod)

# ---------------- train loop ----------------
def train_one_epoch(model, controlnet, loader, optimizer, device, alphas_cum):
    model.eval(); controlnet.train()
    loss_sum, n = 0.0, 0

    for cond_img, gt_img, prompts in loader:
        cond_img = cond_img.to(device).float()
        gt_img   = gt_img.to(device).float()

        # 1) encode GT -> latent
        with torch.no_grad():
            z_enc = model.encode_first_stage(gt_img*2-1)
            z = z_enc.sample() * 0.18215

        B = z.shape[0]
        t = torch.randint(0, alphas_cum.shape[0], (B,), device=device)
        a = alphas_cum[t].to(device).view(B,1,1,1)
        eps = torch.randn_like(z)
        x_t = a.sqrt()*z + (1-a).sqrt()*eps

        # 2) text cond
        with torch.no_grad():
            c0 = model.get_learned_conditioning(list(prompts))
        c = c0.detach().requires_grad_(True)

        # 3) ControlNet forward
        bias = controlnet(cond_img)
        b8 = bias["b8"]
        b8_resized = F.interpolate(b8, size=x_t.shape[-2:], mode="bilinear", align_corners=False)
        b8_proj = controlnet.to_latent(b8_resized)
        x_t_control = (x_t.detach() + 0.01 * b8_proj).float().requires_grad_(True)

        # 4) forward SD
        eps_pred = model.apply_model(x_t_control, t, {"c_crossattn":[c]})

        # 5) loss & backward
        loss = F.mse_loss(eps_pred, eps)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        loss_sum += loss.item() * B; n += B

    return loss_sum / max(1,n)

# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_json", required=True)
    ap.add_argument("--img_dir", required=True)
    ap.add_argument("--teacher_pth", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--save_path", type=str, default="p3_ckpt.pth")
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--zero_conv", action="store_true",
                    help="Use ZeroConv initialization for ControlNet")
    args = ap.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    assert _try_import_course_sd(), "Please `pip install -e stable-diffusion` first."
    model = _load_course_sd_model(args.teacher_pth).to(device).eval().float()
    for p in model.parameters(): p.requires_grad_(False)

    # disable checkpoint flag
    if hasattr(model, "model") and hasattr(model.model, "diffusion_model"):
        dm = model.model.diffusion_model
        if hasattr(dm, "use_checkpoint"): dm.use_checkpoint = False
        for m in dm.modules():
            if hasattr(m, "checkpoint"): m.checkpoint = False

    # ✳️ 使用 ZeroConv 模式
    controlnet = TinyControlNet(in_channels=3, use_zero_conv=args.zero_conv).to(device).float()
    print(f"[Info] ControlNet mode: {'ZeroConv' if args.zero_conv else 'NormalConv'}")

    ds = CtrlDataset(args.train_json, args.img_dir)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                    num_workers=4, pin_memory=True, drop_last=True)

    optimizer = torch.optim.AdamW(controlnet.parameters(), lr=args.lr,
                                  betas=(0.9,0.99), weight_decay=1e-4)

    # ✳️ Cosine LR Scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.1
    )

    _, alphas_cum = noise_schedule(); alphas_cum = alphas_cum.to(device)

    save_dir = os.path.dirname(args.save_path)
    if save_dir: os.makedirs(save_dir, exist_ok=True)

    best = float("inf")
    for epoch in range(1, args.epochs+1):
        tr = train_one_epoch(model, controlnet, dl, optimizer, device, alphas_cum)
        print(f"[Epoch {epoch}] train loss: {tr:.6f} | lr: {scheduler.get_last_lr()[0]:.6e}")
        scheduler.step()

        if tr < best:
            best = tr
            torch.save(controlnet.state_dict(), args.save_path)
            print(f"[Save] {args.save_path} (best so far: {best:.6f})")

    torch.save(controlnet.state_dict(), args.save_path)
    print(f"[Done] saved to {args.save_path}")

if __name__ == "__main__":
    main()
