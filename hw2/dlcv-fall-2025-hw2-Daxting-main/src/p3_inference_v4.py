#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Inference with Control Residual Head (v4)
- CFG：對 eps_u、eps_c 都加相同 control residual（與文字無關），維持作業規格
- 控制頭結構需與訓練一致（UNet v4）
"""
import os, json, random, argparse, numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

# ---- SD helpers ----
def _try_import_course_sd():
    try:
        from omegaconf import OmegaConf; from ldm.util import instantiate_from_config
        return True
    except Exception: return False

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

# ---- Control branch (same as train v4) ----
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
    def __init__(self, in_ch=3, mid=128):
        super().__init__()
        c1 = mid//2
        c2 = mid
        c3 = mid*2

        self.e1 = conv_block(in_ch, c1)
        self.d1 = nn.Conv2d(c1, c1, 3, stride=2, padding=1)
        self.e2 = conv_block(c1, c2)
        self.d2 = nn.Conv2d(c2, c2, 3, stride=2, padding=1)
        self.e3 = conv_block(c2, c3)

        self.u1 = nn.ConvTranspose2d(c3, c2, 2, stride=2)
        self.d4 = conv_block(c2 + c2, c2)
        self.u2 = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.d5 = conv_block(c1 + c1, c1)

        self.head = ZeroConv2d(c1, 4, 1)

    def forward(self, cond_img, out_hw):
        x1 = self.e1(cond_img)       # 256
        x  = self.d1(x1)             # 128
        x2 = self.e2(x)              # 128
        x  = self.d2(x2)             # 64
        x3 = self.e3(x)              # 64

        x  = self.u1(x3)             # 128
        x  = torch.cat([x, x2], dim=1)
        x  = self.d4(x)
        x  = self.u2(x)              # 256
        x  = torch.cat([x, x1], dim=1)
        x  = self.d5(x)

        r  = self.head(x)            # (B,4,256,256)
        r  = F.interpolate(r, size=out_hw, mode="bilinear", align_corners=False)
        return r

# ---- IO helpers ----
def parse_prompt_json(path):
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

def load_condition_tensor(base_dir, rel, device):
    p = os.path.join(base_dir, rel)
    if not os.path.exists(p):
        base=os.path.dirname(p); name=os.path.basename(p)
        for sub in ["source","target","images","testing","test","training"]:
            alt=os.path.join(base,sub,name)
            if os.path.exists(alt): p=alt; break
    img = Image.open(p).convert("RGB").resize((256,256), Image.BICUBIC)
    arr=(np.array(img).astype(np.float32)/255.0).transpose(2,0,1)
    return torch.from_numpy(arr)[None].to(device)

# ---- sampler ----
def ddim_timesteps(num_steps, total_timesteps=1000):
    c = total_timesteps // max(1,num_steps)
    return np.flip(np.arange(0, total_timesteps, c), axis=0).copy()

@torch.no_grad()
def p_step(sd, x, t, c_txt, r_ctrl, control_scale, guidance_scale):
    B = x.shape[0]
    uc = sd.get_learned_conditioning([""]*B)

    eps_c_base = sd.apply_model(x, t, {"c_crossattn":[c_txt]})
    eps_u_base = sd.apply_model(x, t, {"c_crossattn":[uc]})

    eps_c = eps_c_base + control_scale * r_ctrl
    eps_u = eps_u_base + control_scale * r_ctrl

    eps = eps_u + guidance_scale * (eps_c - eps_u)

    # 粗略 DDIM x0 估計（課程框架下簡化）
    alpha_t = (1 - (t.float()+1)/1000.0).clamp(1e-4, 0.999)
    sqrt_a  = alpha_t.sqrt().view(-1,1,1,1)
    sqrt_1m = (1 - alpha_t).sqrt().view(-1,1,1,1)
    x0 = (x - sqrt_1m * eps) / sqrt_a
    return x0

@torch.no_grad()
def run_one(sd, ctrl, cond_img, prompt, steps, scale, control_scale, H=512, W=512, device="cuda"):
    x = torch.randn(1,4,H//8,W//8, device=device)
    c = sd.get_learned_conditioning([prompt])

    r_ctrl = ctrl(cond_img, out_hw=(H//8,W//8))
    ts = ddim_timesteps(steps)
    t_tensor = torch.full((1,), ts[0], device=device, dtype=torch.long)
    for t in ts:
        t_tensor.fill_(t)
        x = p_step(sd, x, t_tensor, c, r_ctrl, control_scale, scale)

    img = sd.decode_first_stage(x)
    img = (img.clamp(-1,1)+1)/2
    img = (img[0].permute(1,2,0).cpu().numpy()*255).astype(np.uint8)
    return Image.fromarray(img)

# ---- main ----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_prompt", required=True)
    ap.add_argument("--input_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--teacher_pth", required=True)
    ap.add_argument("--control_ckpt", default=None)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--scale", type=float, default=7.5)
    ap.add_argument("--control_scale", type=float, default=1.0)
    ap.add_argument("--mid", type=int, default=128, help="需與訓練一致")
    ap.add_argument("--H", type=int, default=512)
    ap.add_argument("--W", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    assert _try_import_course_sd()
    sd = _load_course_sd_model(args.teacher_pth).to(device).eval()

    ctrl = ControlResidualUNet(in_ch=3, mid=args.mid).to(device).eval()
    if args.control_ckpt and os.path.exists(args.control_ckpt):
        ctrl.load_state_dict(torch.load(args.control_ckpt, map_location="cpu"))
        print(f"[Info] Loaded control head: {args.control_ckpt}")

    items = parse_prompt_json(args.input_prompt)
    for it in items:
        src = it.get("source") or it.get("control") or it.get("cond")
        prompt = it.get("prompt") or it.get("text") or ""
        tgt = it.get("target") or it.get("save_as") or os.path.basename(src)

        cond = load_condition_tensor(args.input_dir, src, device)
        cond = F.interpolate(cond,(256,256),mode="bilinear",align_corners=False)

        img = run_one(sd, ctrl, cond, prompt, args.steps, args.scale,
                      args.control_scale, H=args.H, W=args.W, device=device)
        outp = os.path.join(args.output_dir, tgt)
        os.makedirs(os.path.dirname(outp), exist_ok=True)
        img.save(outp)
        print(f"[Done] {tgt}")

if __name__ == "__main__":
    main()
