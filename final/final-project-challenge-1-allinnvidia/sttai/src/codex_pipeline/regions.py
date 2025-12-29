from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import math
import numpy as np
import pycocotools.mask as mask_utils


class RLEDecodeError(RuntimeError):
    """Raised when mask decoding fails."""


@dataclass
class RegionFeature:
    index: int
    bbox: tuple
    centroid: tuple
    area: int
    z_median: float
    z_iqr: Optional[float]

    def to_line(self, include_iqr: bool) -> str:
        bbox_str = f"({self.bbox[0]},{self.bbox[1]},{self.bbox[2]},{self.bbox[3]})"
        centroid_str = f"({self.centroid[0]:.1f},{self.centroid[1]:.1f})"
        parts = [
            f"R{self.index}: bbox={bbox_str}",
            f"c={centroid_str}",
            f"area={self.area}",
            f"z={self.z_median:.3f}",
        ]
        if include_iqr and self.z_iqr is not None:
            parts.append(f"iqr={self.z_iqr:.3f}")
        return ", ".join(parts)


def compute_region_features(
    rles: List[dict],
    depth_norm: np.ndarray,
    include_iqr: bool,
) -> List[RegionFeature]:
    features: List[RegionFeature] = []
    for idx, rle in enumerate(rles):
        try:
            mask = _decode_mask(rle)
        except Exception as exc:
            raise RLEDecodeError(str(exc)) from exc
        area = int(mask.sum())
        if area == 0:
            bbox = (0, 0, 0, 0)
            centroid = (0.0, 0.0)
            z_med = 0.0
            z_iqr = 0.0
        else:
            ys, xs = np.nonzero(mask)
            xmin = int(xs.min())
            xmax = int(xs.max())
            ymin = int(ys.min())
            ymax = int(ys.max())
            bbox = (xmin, ymin, xmax, ymax)
            centroid = (float(xs.mean()), float(ys.mean()))
            region_depth = depth_norm[mask]
            z_med = float(np.median(region_depth))
            if include_iqr and region_depth.size > 1:
                q75, q25 = np.percentile(region_depth, [75, 25])
                z_iqr = float(q75 - q25)
            else:
                z_iqr = None
        features.append(
            RegionFeature(
                index=idx,
                bbox=bbox,
                centroid=centroid,
                area=area,
                z_median=z_med,
                z_iqr=z_iqr,
            )
        )
    return features


def _decode_mask(rle: dict) -> np.ndarray:
    counts = rle["counts"]
    if isinstance(counts, str):
        counts = counts.encode("latin-1")
    encoded = {"size": rle["size"], "counts": counts}
    mask = mask_utils.decode(encoded)
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    return mask.astype(bool)


def compute_pair_proxies(
    features: List[RegionFeature],
    indices: List[int],
) -> Optional[Dict[str, float]]:
    if len(indices) < 2:
        return None
    i, j = indices[0], indices[1]
    if i < 0 or j < 0 or i >= len(features) or j >= len(features):
        return None
    ci = features[i].centroid
    cj = features[j].centroid
    dx = ci[0] - cj[0]
    dy = ci[1] - cj[1]
    d_xy = math.hypot(dx, dy)
    d_z = abs(features[i].z_median - features[j].z_median)
    return {"d_xy": float(d_xy), "d_z": float(d_z)}
