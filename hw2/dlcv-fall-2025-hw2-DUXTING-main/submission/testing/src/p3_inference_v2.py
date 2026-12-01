#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, json, random, argparse, numpy as np
from PIL import Image
import torch

# ======================================================
# basic utils
# ======================================================
def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)

# ======================================================
# ZeroConv2d + TinyControlNet
# ======================================================
class ZeroConv2d(torch.nn.Conv2d):
    """Zero-initialized Conv2d: output=0 at start, safe for fine-tuning."""
    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, padding=0):
        super().__init__(in_channels, out_channels, kernel_size, stride, padding)
        torch.nn.init.zeros_(self.weight)
        if self.bias is not None:
            torch.nn.init.zeros_(self.bias)

class TinyControlNet(torch.nn.Module):
    def __init__(self, in_channels=3, mid_channels=64, use_zero_conv=False):
        super().__init__()
        self.encoder = torch.nn.Sequential(
            torch.nn.Conv2d(in_channels, mid_channels, 3, padding=1),
            torch.nn.SiLU(),
            torch.nn.Conv2d(mid_channels, mid_channels, 3, stride=2, padding=1),
            torch.nn.SiLU(),
            torch.nn.Conv2d(mid_channels, mid_channels, 3, stride=2, padding=1),
            torch.nn.SiLU(),
        )
        # 決定是否使用 ZeroConv
        Conv = ZeroConv2d if use_zero_conv else torch.nn.Conv2d
        self.to_bias_8   = Conv(mid_channels, 320, 1)
        self.to_bias_16  = Conv(mid_channels, 640, 1)
        self.to_bias_32  = Conv(mid_channels, 1280, 1)
        self.to_bias_mid = Conv(mid_channels, 1280, 1)
        self.to_latent   = Conv(320, 4, 1)

    def forward(self, cond_img_256):
        x = self.encoder(cond_img_256)
        def down2(z): return torch.nn.functional.avg_pool2d(z, 2, 2)
        b8 = self.to_bias_8(x)
        x16 = down2(x); b16 = self.to_bias_16(x16)
        x32 = down2(x16); b32 = self.to_bias_32(x32)
        bmid = self.to_bias_mid(x32)
        return {"b8": b8, "b16": b16, "b32": b32, "bmid": bmid}


# ======================================================
# helpers for SD model loading
# ======================================================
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
    if "state_dict" in pl_sd:
        pl_sd = pl_sd["state_dict"]
    model = instantiate_from_config(conf.model)
    model.load_state_dict(pl_sd, strict=False)
    print("[Info] Loaded SD base.")
    return model

# ======================================================
# JSON parser
# ======================================================
def parse_prompt_json(path):
    with open(path, "r", encoding="utf-8") as f:
        txt = f.read().strip()
    if txt.startswith("["):
        data = json.loads(txt)
    else:
        try:
            data = json.loads(txt)
        except:
            data = [json.loads(l) for l in txt.splitlines() if l.strip()]
    if isinstance(data, dict) and "data" in data:
        data = data["data"]
    return data

# ======================================================
# sampling utils
# ======================================================
def ddim_timesteps(num_steps, total_timesteps=1000):
    c = total_timesteps // num_steps
    return np.flip(np.arange(0, total_timesteps, c), axis=0).copy()

def text_encode(model, prompts):
    return model.get_learned_conditioning(prompts)

def p_sample_step(model, x, t, c, b8_proj, control_scale, guidance_scale):
    B = x.shape[0]
    uc = model.get_learned_conditioning([""] * B)
    x_ctrl = x + (0.01 * control_scale) * b8_proj
    eps_c = model.apply_model(x_ctrl, t, {"c_crossattn": [c]})
    eps_u = model.apply_model(x_ctrl, t, {"c_crossattn": [uc]})
    eps = eps_u + guidance_scale * (eps_c - eps_u)
    alpha_t = torch.tensor(1 - (t.float()+1)/1000.0, device=x.device).clamp(1e-4,0.999)
    x0 = (x - (1-alpha_t).sqrt()[:,None,None,None]*eps) / alpha_t.sqrt()[:,None,None,None]
    return x0

def run_one_sample(model, controlnet, cond_img, prompt, steps, scale, control_scale, H=512, W=512, device="cuda"):
    x = torch.randn(1,4,H//8,W//8,device=device)
    c = text_encode(model,[prompt])
    ctrl = controlnet(torch.nn.functional.interpolate(cond_img,(256,256)))
    b8 = ctrl["b8"]
    b8_proj = controlnet.to_latent(
        torch.nn.functional.interpolate(b8,size=(H//8,W//8),mode="bilinear",align_corners=False)
    )
    ts = ddim_timesteps(steps)
    t_tensor = torch.full((1,), ts[0], device=device, dtype=torch.long)
    for i,t in enumerate(ts):
        t_tensor.fill_(t)
        x = p_sample_step(model,x,t_tensor,c,b8_proj,control_scale,scale)
    img = model.decode_first_stage(x)
    img = (img.clamp(-1,1)+1)/2
    img = (img[0].permute(1,2,0).cpu().numpy()*255).astype(np.uint8)
    return Image.fromarray(img)

def load_condition_tensor(path, device):
    if not os.path.exists(path):
        base=os.path.dirname(path); name=os.path.basename(path)
        for sub in ["source","target","images","testing","test"]:
            alt=os.path.join(base,sub,name)
            if os.path.exists(alt):
                path=alt; break
    img = Image.open(path).convert("RGB").resize((256,256),Image.BICUBIC)
    arr=(np.array(img).astype(np.float32)/255.0).transpose(2,0,1)
    return torch.from_numpy(arr)[None].to(device)

# ======================================================
# main
# ======================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_prompt", required=True)
    ap.add_argument("--input_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--teacher_pth", required=True)
    ap.add_argument("--control_ckpt", required=False, default=None)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--scale", type=float, default=7.5)
    ap.add_argument("--control_scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--zero_conv", action="store_true",
                    help="Use ZeroConv initialization for ControlNet")
    args = ap.parse_args()

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert _try_import_course_sd()
    model = _load_course_sd_model(args.teacher_pth).to(device).eval()

    controlnet = TinyControlNet(in_channels=3, use_zero_conv=args.zero_conv).to(device).eval()
    print(f"[Info] ControlNet mode: {'ZeroConv' if args.zero_conv else 'NormalConv'}")

    if args.control_ckpt and os.path.exists(args.control_ckpt):
        controlnet.load_state_dict(torch.load(args.control_ckpt, map_location="cpu"))
        print(f"[Info] Loaded ControlNet {args.control_ckpt}")

    items = parse_prompt_json(args.input_prompt)
    for it in items:
        src = it.get("source") or it.get("control") or it.get("cond")
        prompt = it.get("prompt") or it.get("text") or ""
        tgt = it.get("target") or it.get("save_as") or os.path.basename(src)
        cond = load_condition_tensor(os.path.join(args.input_dir, src), device)
        img = run_one_sample(model, controlnet, cond, prompt,
                             args.steps, args.scale, args.control_scale, device=device)
        img.save(os.path.join(args.output_dir, tgt))
        print(f"[Done] {tgt}")

if __name__ == "__main__":
    main()
