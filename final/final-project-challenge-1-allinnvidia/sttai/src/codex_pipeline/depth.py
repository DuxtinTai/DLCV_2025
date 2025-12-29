from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Tuple

import numpy as np
from PIL import Image, ImageFile

from .config import RunConfig

ImageFile.LOAD_TRUNCATED_IMAGES = True


def load_rgb(path) -> Image.Image:
    return Image.open(path).convert("RGB")


def load_depth(path) -> np.ndarray:
    return np.array(Image.open(path))


def normalize_depth(array: np.ndarray, config: RunConfig) -> Tuple[np.ndarray, dict]:
    mode = config.depth_mode
    info = {"mode": mode, "p1": None, "p99": None}
    arr = array.astype("float32")
    if mode == "linear":
        norm = arr / 255.0
        return norm, info
    if mode == "percentile":
        p1 = np.percentile(arr, config.percentile_low)
        p99 = np.percentile(arr, config.percentile_high)
        scale = max(p99 - p1, 1e-5)
        norm = (arr - p1) / scale
        norm = np.clip(norm, 0.0, 1.0)
        info["p1"] = float(p1)
        info["p99"] = float(p99)
        return norm, info
    raise ValueError(f"Unsupported depth mode: {mode}")


def depth_to_image(norm_depth: np.ndarray) -> Image.Image:
    scaled = np.clip(norm_depth * 255.0, 0, 255).astype("uint8")
    return Image.fromarray(scaled).convert("RGB")
