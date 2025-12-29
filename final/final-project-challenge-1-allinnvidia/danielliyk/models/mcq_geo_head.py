"""
Lightweight geometry-based MCQ fallback.

This exists so inference can run even if the MCQ ResNet head is used (the main path)
or when a geometry-only baseline is desired.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from .rle_utils import rle_to_mask


def mask_stats(rle: dict, depth: np.ndarray | None = None) -> Tuple[Optional[Tuple[float, float]], float, float]:
    """Return (center, area, median_depth) for a single RLE mask."""
    mask = rle_to_mask(rle)
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None, 0.0, float("nan")
    cx = float(xs.mean())
    cy = float(ys.mean())
    area = float(mask.sum())
    if depth is not None:
        vals = depth[mask > 0]
        if vals.size:
            return (cx, cy), area, float(np.median(vals))
    return (cx, cy), area, float("nan")


def predict_mcq_geo(
    item: Dict,
    depth: np.ndarray | None = None,
    forced_relation: str | None = None,
    forced_anchor: int | None = None,
) -> str:
    """
    Minimal geometry heuristic: pick the largest mask (or forced anchor if provided).
    This is only a fallback; the main path should use the MCQ ResNet head.
    """
    rles = item.get("rle", [])
    if not rles:
        return "0"
    if forced_anchor is not None and 0 <= forced_anchor < len(rles):
        return str(forced_anchor)
    areas = []
    for idx, rle in enumerate(rles):
        _, area, _ = mask_stats(rle, depth)
        areas.append((area, idx))
    if not areas:
        return "0"
    areas.sort(reverse=True)
    return str(areas[0][1])

