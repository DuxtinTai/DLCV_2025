#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
P1-1 Zero-shot inference with origin LLaVA (Yes/No) for POPE dataset.

Usage (TA style):
python3 src/p1_llava_infer.py \
    --ann_json ./hw3_data/p1_data/val.json \
    --images_root ./hw3_data/p1_data/images/val \
    --llava_weight liuhaotian/llava-v1.5-7b \
    --out_json pred.json

Notes:
- 不需手動下載模型；會自動使用 Hugging Face cache。
- 嚴格輸出單字 "Yes" 或 "No"。
- 相容不同 llava 版本（system message、generate 參數）
- 相容 annotation 鍵名（含 image_source）與無副檔名圖片
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional
import random

import numpy as np

import torch
from PIL import Image

# ---- make project dirs importable ----
THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = THIS_FILE.parents[1]        # <repo_root>/ (假設 src 在這個層級)
SRC_DIR = PROJECT_ROOT / "src"
for p in [PROJECT_ROOT, SRC_DIR]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

# LLaVA 官方 API（使用作業提供的 llava）
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.conversation import conv_templates

from vcd_utils.vcd_add_noise import add_diffusion_noise
from vcd_utils.vcd_sample import evolve_vcd_sampling, set_vcd_deterministic

# -----------------------------
# Helpers
# -----------------------------

QUESTION_KEYS = ["question", "text", "query", "q", "prompt", "instruction"]
IMAGE_KEYS    = ["image_source", "image", "img", "image_id", "img_id", "file_name", "filename", "path"]


def find_key(d: Dict[str, Any], candidates: List[str]) -> str:
    for k in candidates:
        if k in d:
            return k
    # 嘗試大小寫/去空白
    lower_map = {k.lower(): k for k in d.keys()}
    for c in candidates:
        if c.lower() in lower_map:
            return lower_map[c.lower()]
    raise KeyError(f"Cannot find any of keys {candidates} in: {list(d.keys())}")


def normalize_image_path(name: str, images_root: Path) -> Path:
    """支援無副檔名（自動補 .jpg/.png…），也支援已給相對/絕對路徑。"""
    p = Path(name)
    if p.is_absolute() and p.exists():
        return p
    candidate = images_root / name
    if candidate.suffix and candidate.exists():
        return candidate
    for ext in [".jpg", ".jpeg", ".png", ".webp", ".bmp"]:
        cand = images_root / (name + ext)
        if cand.exists():
            return cand
    # 最後就回傳拼接（讓 FileNotFoundError 去報）
    return candidate


def load_image_rgb(path: Path) -> Image.Image:
    img = Image.open(path)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


# === 相容式 prompt builder ===
def build_prompt(question: str) -> str:
    """
    用 LLaVA 對話模板組 prompt；相容不同 llava 版本：
    - 新版：conv.set_system_message()
    - 舊版：conv.system 或 conv.system_message
    - 都沒有：把規則附在使用者訊息裡
    """
    system_hint = (
        "You are a helpful visual assistant. "
        "Answer strictly with a single word: Yes or No."
    )

    # 盡量用 llava 模板，fallback 到第一個模板
    key_order = ["llava_v1", "llava_v1.5", "llava_llama_2", "vicuna", "plain"]
    for k in key_order:
        if k in conv_templates:
            conv = conv_templates[k].copy()
            break
    else:
        conv = list(conv_templates.values())[0].copy()

    # 相容不同 llava 版本的 system 設定
    if hasattr(conv, "set_system_message"):
        conv.set_system_message(system_hint)
    elif hasattr(conv, "system"):
        conv.system = system_hint
    elif hasattr(conv, "system_message"):
        conv.system_message = system_hint
    else:
        # 沒 system 欄位就塞進 user 訊息
        question = f"{question}\n\nAnswer strictly with a single word: Yes or No."

    conv.append_message(conv.roles[0], f"<image>\n{question.strip()}")
    conv.append_message(conv.roles[1], None)
    return conv.get_prompt()


def prune_yes_no(text: str) -> str:
    """
    將模型長句裁成單字 "Yes" 或 "No"（保守規則）。
    """
    if not text:
        return "No"
    s = text.strip().lower().replace("</s>", "").strip()
    if s.startswith("yes"): return "Yes"
    if s.startswith("no"):  return "No"
    for token in [" yes", "\nyes", ". yes", ": yes", "=> yes"]:
        if token in s: return "Yes"
    for token in [" no", "\nno", ". no", ": no", "=> no"]:
        if token in s: return "No"
    if "yes" in s and "no" not in s: return "Yes"
    return "No"


def llava_generate(model, tokenizer, prompt_ids, image_tensor, *,
                   temperature: float, top_p: float, max_new_tokens: int,
                   image_tensor_cd=None, use_vcd: bool = False,
                   cd_alpha: float = 0.5, cd_beta: float = 0.1,
                   deterministic: bool = False):
    """
    兼容不同 llava/transformers 版本的 generate 參數名稱：
    - 新版：images=...
    - 舊版：pixel_values=...
    - 有些更舊：不吃影像 kwarg（內部處理）
    """
    do_sample = temperature > 0.0
    if deterministic:
        if use_vcd:
            do_sample = True
            if temperature <= 0.0:
                temperature = 1.0
        else:
            do_sample = False
            temperature = 0.0
            top_p = 1.0

    gen_kwargs = dict(
        input_ids=prompt_ids,
        do_sample=do_sample,
        temperature=temperature,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
        use_cache=True
    )

    primary_kwargs = dict(images=image_tensor)
    if use_vcd and image_tensor_cd is not None:
        primary_kwargs.update({
            "images_cd": image_tensor_cd,
            "cd_alpha": cd_alpha,
            "cd_beta": cd_beta,
        })

    try:
        return model.generate(**primary_kwargs, **gen_kwargs)
    except TypeError:
        try:
            if "images_cd" in primary_kwargs:
                primary_kwargs = {
                    "pixel_values": image_tensor,
                    "images_cd": image_tensor_cd,
                    "cd_alpha": cd_alpha,
                    "cd_beta": cd_beta,
                }
            else:
                primary_kwargs = {"pixel_values": image_tensor}
            return model.generate(**primary_kwargs, **gen_kwargs)
        except TypeError:
            return model.generate(**gen_kwargs)


# -----------------------------
# Inference
# -----------------------------

def run_inference(
    ann_path: Path,
    images_root: Path,
    llava_weight: str,
    out_path: Path,
    device: Optional[str] = None,
    max_new_tokens: int = 32,
    temperature: float = 0.0,
    top_p: float = 1.0,
    include_raw: bool = False,
    use_vcd: bool = False,
    cd_alpha: float = 0.5,
    cd_beta: float = 0.1,
    cd_noise_step: int = 200,
    seed: Optional[int] = None,
    deterministic: bool = False,
) -> None:

    disable_torch_init()

    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if torch.backends.cudnn.is_available():
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        if hasattr(torch, "use_deterministic_algorithms"):
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except Exception:
                pass
    else:
        if torch.backends.cudnn.is_available():
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = True
        if hasattr(torch, "use_deterministic_algorithms"):
            try:
                torch.use_deterministic_algorithms(False)
            except Exception:
                pass

    set_vcd_deterministic(deterministic)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    target_device = torch.device(device)

    if target_device.type == "cuda" and target_device.index is not None:
        torch.cuda.set_device(target_device.index)

    device_str = str(target_device)

    if use_vcd:
        evolve_vcd_sampling()
        print(f"[Info] VCD enabled (alpha={cd_alpha}, beta={cd_beta}, noise_step={cd_noise_step})")

    # 載入 LLaVA（穩健 kwargs + 明確 model_name）
    print(f"[Info] Loading LLaVA weights from: {llava_weight} on {device_str}")
    name_guess = os.path.basename(str(llava_weight)).lower()
    model_name = "llava-v1.5-7b" if "llava" not in name_guess else name_guess

    if target_device.type == "cuda":
        device_map = {"": device_str}
    elif target_device.type == "cpu":
        device_map = {"": "cpu"}
    else:
        device_map = "auto"

    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path=llava_weight,
        model_base=llava_weight,
        model_name=model_name,
        device_map=device_map,
        device=device_str
    )
    if hasattr(model, "enable_vcd"):
        model.enable_vcd(use_vcd)
    model.eval()

    # 讀取 annotations
    print(f"[Info] Loading annotations: {ann_path}")
    with open(ann_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 若是 dict 包 data/list，就攤平它
    if isinstance(data, dict):
        for k in ["data", "annotations", "results", "items"]:
            if k in data and isinstance(data[k], list):
                data = data[k]
                break

    assert isinstance(data, list), "Annotation JSON should be a list of QA items."

    debug_raw = os.environ.get("P1_DEBUG_RAW", "0") in {"1", "true", "True"}
    outputs = []
    use_amp = (target_device.type == "cuda")
    autocast_kwargs = dict(device_type=target_device.type, enabled=use_amp)
    if use_amp:
        autocast_kwargs["dtype"] = torch.float16

    empty_raw_count = 0

    for idx, item in enumerate(data):
        try:
            q_key = find_key(item, QUESTION_KEYS)
            i_key = find_key(item, IMAGE_KEYS)
        except KeyError as e:
            raise KeyError(f"[Error] Item {idx} missing keys: {e}")

        question = str(item[q_key])
        image_rel = str(item[i_key])
        image_path = normalize_image_path(image_rel, images_root)

        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        image = load_image_rgb(image_path)

        # 準備 prompt
        prompt = build_prompt(question)

        # 準備影像張量：LLaVA 使用 image_processor
        image_tensor = image_processor.preprocess(
            image, return_tensors="pt"
        )["pixel_values"].to(target_device)

        image_tensor_cd = None
        if use_vcd:
            image_tensor_cd = add_diffusion_noise(image_tensor, cd_noise_step)

        # 轉成對應 tokenizer
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(target_device)
        prompt_len = input_ids.shape[-1]

        # 多模態 forward（相容 generate）
        with torch.no_grad():
            with torch.autocast(**autocast_kwargs):
                output_ids = llava_generate(
                    model,
                    tokenizer,
                    input_ids,
                    image_tensor=image_tensor,
                    image_tensor_cd=image_tensor_cd,
                    temperature=temperature,
                    top_p=top_p,
                    max_new_tokens=max_new_tokens,
                    use_vcd=use_vcd,
                    cd_alpha=cd_alpha,
                    cd_beta=cd_beta,
                    deterministic=deterministic,
                )

        generated_ids = output_ids[0]
        if prompt_len > 0:
            generated_ids = generated_ids[prompt_len:]
        answer_ids = generated_ids.detach().cpu()
        answer_tokens = answer_ids.tolist() if hasattr(answer_ids, "tolist") else list(answer_ids)

        decoded_primary = tokenizer.decode(answer_tokens, skip_special_tokens=True).strip()
        decoded_raw = tokenizer.decode(answer_tokens, skip_special_tokens=False).strip()

        if decoded_primary:
            raw_for_prune = decoded_primary
        elif decoded_raw:
            raw_for_prune = decoded_raw
        else:
            raw_for_prune = ""

        if not raw_for_prune:
            empty_raw_count += 1
        pred = prune_yes_no(raw_for_prune)

        # 保留基本資訊（TA 會依順序比對）
        entry = {
            "image_source": image_rel,
            "question": question,
            "predict": pred.lower()
        }
        if include_raw:
            entry["raw_answer"] = raw_for_prune if raw_for_prune else pred
            entry["raw_answer_raw"] = decoded_raw if decoded_raw else (decoded_primary if decoded_primary else pred)
            if debug_raw and idx < 3:
                print("[DEBUG] image:", image_rel)
                print("[DEBUG] question:", question)
                print("[DEBUG] prompt_len:", prompt_len, "| output_len:", output_ids.shape[-1])
                print("[DEBUG] answer_token_sample:", answer_tokens[:32])
                print("[DEBUG] raw_primary:", decoded_primary)
                print("[DEBUG] raw_full:", decoded_raw)
                print("[DEBUG] pred:", pred)
        outputs.append(entry)

        if (idx + 1) % 50 == 0:
            print(f"[Info] Processed {idx + 1}/{len(data)} samples")

    # 寫出檔案
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(outputs, f, ensure_ascii=False, indent=2)

    print(f"[Done] Saved predictions to: {out_path} ({len(outputs)} items)")
    if include_raw and empty_raw_count > 0:
        print(f"[WARN] {empty_raw_count} samples produced empty raw outputs; stored pruned Yes/No instead.")
    if target_device.type == "cuda":
        # Free VRAM eagerly before the process exits to avoid starving follow-up runs.
        try:
            torch.cuda.synchronize()
        except RuntimeError:
            pass
        del model
        if image_processor is not None:
            del image_processor
        del tokenizer
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()


# -----------------------------
# Main
# -----------------------------

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann_json", type=str, required=True, help="Path to annotation json (e.g., p1_data/val.json)")
    ap.add_argument("--images_root", type=str, required=True, help="Path to images root (e.g., p1_data/images/val)")
    ap.add_argument("--llava_weight", type=str, required=True, help="Model id or local path (e.g., liuhaotian/llava-v1.5-7b)")
    ap.add_argument("--out_json", type=str, required=True, help="Output pred json path")
    ap.add_argument("--max_new_tokens", type=int, default=32)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--device", type=str, default=None, help="Torch device string, e.g., cuda, cuda:1, cpu")
    ap.add_argument("--include_raw", action="store_true", help="Include raw decoded answers in output for debugging")
    ap.add_argument("--use_vcd", action="store_true", help="Enable visual contrastive decoding during generation")
    ap.add_argument("--cd_alpha", type=float, default=0.5, help="VCD alpha parameter controlling contrast strength")
    ap.add_argument("--cd_beta", type=float, default=0.1, help="VCD beta parameter for adaptive cutoff")
    ap.add_argument("--cd_noise_step", type=int, default=200, help="Diffusion noise step (0-999) for contrastive image")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for reproducible sampling")
    ap.add_argument("--deterministic", action="store_true", help="Force deterministic decoding (greedy / argmax)")
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        run_inference(
            ann_path=Path(args.ann_json),
            images_root=Path(args.images_root),
            llava_weight=args.llava_weight,
            out_path=Path(args.out_json),
            device=args.device,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            include_raw=args.include_raw,
            use_vcd=args.use_vcd,
            cd_alpha=args.cd_alpha,
            cd_beta=args.cd_beta,
            cd_noise_step=args.cd_noise_step,
            seed=args.seed,
            deterministic=args.deterministic,
        )
    except torch.cuda.OutOfMemoryError:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
        raise
