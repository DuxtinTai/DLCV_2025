import numpy as np
from typing import List, Optional

try:
    from pycocotools import mask as mask_utils
except ImportError as exc:
    raise ImportError(
        "pycocotools is required for RLE decoding. Please install via "
        "`pip install pycocotools`."
    ) from exc


def rle_to_mask(rle: dict) -> np.ndarray:
    """Decode a single RLE dict to a binary mask (H, W) using pycocotools."""
    mask = mask_utils.decode(rle)
    # mask_utils.decode returns HxW or HxWxN; here it's a single mask so shape (H, W)
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    return mask.astype(np.uint8)


def center_of_mask(mask: np.ndarray) -> Optional[tuple[float, float]]:
    """Return (x, y) center of a binary mask, or None if empty."""
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    return float(xs.mean()), float(ys.mean())


def center_of_rle(rle: dict) -> Optional[tuple[float, float]]:
    """Return center (x, y) from RLE directly."""
    mask = rle_to_mask(rle)
    return center_of_mask(mask)
