#!/usr/bin/env python3

from __future__ import annotations

import argparse
import gzip
import io
from pathlib import Path
from typing import Optional
import torch


def _to_half(state_dict: Optional[dict]) -> Optional[dict]:
    if state_dict is None:
        return None
    return {k: v.detach().to(dtype=torch.float16).cpu() for k, v in state_dict.items()}


def _quantize_state_dict(state_dict: Optional[dict]) -> Optional[dict]:
    if state_dict is None:
        return None
    if isinstance(state_dict, dict) and state_dict.get("quantized"):
        return state_dict
    packed = {}
    for key, tensor in state_dict.items():
        base = tensor.detach().to(torch.float32).cpu()
        max_val = float(base.abs().max())
        scale = 1.0 if max_val == 0.0 else max_val / 127.0
        quantized = torch.clamp((base / scale).round(), -128, 127).to(torch.int8).numpy()
        packed[key] = {
            "scale": scale,
            "shape": list(base.shape),
            "data": quantized.tobytes(),
        }
    return {
        "quantized": True,
        "dtype": "float16",
        "tensors": packed,
    }


def _compress_state_dict(state_dict: Optional[dict]) -> Optional[bytes]:
    if state_dict is None:
        return None
    buffer = io.BytesIO()
    torch.save(state_dict, buffer, _use_new_zipfile_serialization=False)
    return gzip.compress(buffer.getvalue(), compresslevel=9)


def _load_payload(payload: Optional[bytes]) -> Optional[dict]:
    if payload is None:
        return None
    if isinstance(payload, (bytes, bytearray)):
        buffer = io.BytesIO(gzip.decompress(payload))
        return torch.load(buffer, map_location="cpu")
    return payload


def convert_checkpoint(src: Path, dst: Path) -> None:
    checkpoint = torch.load(src, map_location="cpu")

    lora_state = _load_payload(checkpoint.get("lora_state_dict"))
    lora_state = _compress_state_dict(_quantize_state_dict(_to_half(lora_state)))
    checkpoint["lora_state_dict"] = lora_state

    projector_state = _load_payload(checkpoint.get("image_projector"))
    projector_state = _compress_state_dict(_quantize_state_dict(_to_half(projector_state)))
    checkpoint["image_projector"] = projector_state

    encoder_state = _load_payload(checkpoint.get("image_encoder"))
    if encoder_state is not None:
        encoder_state = _compress_state_dict(_quantize_state_dict(_to_half(encoder_state)))
        checkpoint["image_encoder"] = encoder_state

    torch.save(checkpoint, dst)


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantize and repack LoRA checkpoint to shrink file size.")
    parser.add_argument("src", type=Path, help="Input checkpoint (.pt)")
    parser.add_argument("dst", type=Path, nargs="?", help="Output checkpoint path")
    args = parser.parse_args()

    src = args.src
    dst = args.dst or src.with_name(src.stem + "_packed.pt")

    convert_checkpoint(src, dst)

    src_size = src.stat().st_size / (1024 * 1024)
    dst_size = dst.stat().st_size / (1024 * 1024)
    print(f"[INFO] Repacked checkpoint saved to {dst} ({dst_size:.2f} MB, was {src_size:.2f} MB)")


if __name__ == "__main__":
    main()
