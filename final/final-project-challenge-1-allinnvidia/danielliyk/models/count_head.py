import argparse
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
from pycocotools import mask as mask_utils

from .data_utils import stream_json_array

MASK_TOKEN = "<mask>"
PALLET_OVERLAP_RATIO = 0.05  # fraction of pallet area that must overlap buffer
BUFFER_COVER_RATIO = 0.02    # fraction of buffer area to tolerate skinny overlaps


def extract_question(item: dict) -> str:
    """Grab the first human turn."""
    for turn in item.get("conversations", []):
        if turn.get("from") == "human":
            return turn.get("value", "")
    return ""


def find_mask_positions(text: str, num_masks: int) -> List[int]:
    """Return string indices of <mask> tokens in order; fall back to 0..N-1 if mismatched."""
    positions: List[int] = []
    start = 0
    while len(positions) < num_masks:
        idx = text.find(MASK_TOKEN, start)
        if idx == -1:
            break
        positions.append(idx)
        start = idx + len(MASK_TOKEN)
    if len(positions) != num_masks:
        positions = list(range(num_masks))
    return positions


def split_mask_roles(question: str, num_masks: int) -> Tuple[List[int], List[int], List[int]]:
    """
    Heuristically split masks into buffer / pallet / shelf buckets using question phrasing.

    - Masks after "buffer masks" and before "pallet masks" are treated as buffers.
    - Masks after "pallet masks" default to pallets.
    - Masks after "shelf" keep their own list for distance-based selection.
    Fallback: first 3 masks are buffers when available; everything else becomes a pallet.
    """
    buffer_idxs: List[int] = []
    pallet_idxs: List[int] = []
    shelf_idxs: List[int] = []

    positions = find_mask_positions(question, num_masks)
    q_low = question.lower()
    buffer_span = q_low.find("buffer mask")
    pallet_span = q_low.find("pallet mask")
    shelf_span = q_low.find("shelf")

    for idx, pos in enumerate(positions):
        if buffer_span != -1 and pos >= buffer_span and (pallet_span == -1 or pos < pallet_span):
            buffer_idxs.append(idx)
        elif pallet_span != -1 and pos >= pallet_span:
            pallet_idxs.append(idx)
        elif shelf_span != -1 and pos >= shelf_span:
            shelf_idxs.append(idx)
        else:
            pallet_idxs.append(idx)

    if not buffer_idxs:
        if num_masks >= 3:
            buffer_idxs = list(range(3))
        elif num_masks >= 1:
            buffer_idxs = [0]
        pallet_idxs = [i for i in range(num_masks) if i not in buffer_idxs]

    if not pallet_idxs:
        pallet_idxs = [i for i in range(num_masks) if i not in buffer_idxs]

    return buffer_idxs, pallet_idxs, shelf_idxs


def mask_center_area(rle: dict) -> Tuple[Tuple[float, float] | None, float, np.ndarray]:
    """Decode RLE to mask and return (center, area, mask)."""
    mask = mask_utils.decode(rle)
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None, 0.0, mask.astype(np.uint8)
    center = (float(xs.mean()), float(ys.mean()))
    area = float(mask.sum())
    return center, area, mask.astype(np.uint8)


def select_buffer_idx(
    buffer_idxs: List[int],
    centers: List[Tuple[float, float] | None],
    question: str,
    shelf_idxs: List[int],
) -> int | None:
    """Pick which buffer to count against based on left/right/closest-to-shelf cues."""
    if not buffer_idxs:
        return None

    q_low = question.lower()
    valid = [i for i in buffer_idxs if centers[i] is not None]
    if not valid:
        return buffer_idxs[0]

    if "left" in q_low and "right" not in q_low:
        return min(valid, key=lambda i: centers[i][0])
    if "right" in q_low:
        return max(valid, key=lambda i: centers[i][0])

    if any(k in q_low for k in ["closest", "nearest"]) and shelf_idxs:
        shelf_idx = next((i for i in shelf_idxs if centers[i] is not None), None)
        if shelf_idx is not None:
            sx, sy = centers[shelf_idx]
            return min(valid, key=lambda i: (centers[i][0] - sx) ** 2 + (centers[i][1] - sy) ** 2)

    return valid[0]


def count_from_item(
    item: dict,
    overlap_ratio: float = PALLET_OVERLAP_RATIO,
    buffer_cover_ratio: float = BUFFER_COVER_RATIO,
) -> int:
    """Geometry-only counting using buffer/pallet masks."""
    rles = item.get("rle", [])
    if not rles:
        return 0

    question = extract_question(item)
    centers: List[Tuple[float, float] | None] = []
    areas: List[float] = []
    masks: List[np.ndarray] = []
    for rle in rles:
        c, a, m = mask_center_area(rle)
        centers.append(c)
        areas.append(a)
        masks.append(m)

    buffer_idxs, pallet_idxs, shelf_idxs = split_mask_roles(question, len(rles))
    target_idx = select_buffer_idx(buffer_idxs, centers, question, shelf_idxs)
    if target_idx is None or target_idx >= len(masks):
        return 0

    buf_mask = masks[target_idx]
    buf_area = max(areas[target_idx], 1.0)

    count = 0
    for idx in pallet_idxs:
        if idx == target_idx or idx >= len(masks):
            continue
        pallet_mask = masks[idx]
        if pallet_mask.shape != buf_mask.shape:
            if pallet_mask.shape[::-1] == buf_mask.shape:
                pallet_mask = pallet_mask.T
            else:
                continue
        inter = float(np.logical_and(buf_mask > 0, pallet_mask > 0).sum())
        if inter <= 0:
            continue
        pallet_area = max(float(pallet_mask.sum()), 1.0)
        if (inter / pallet_area) >= overlap_ratio or (inter / buf_area) >= buffer_cover_ratio:
            count += 1
    return count


def predict_count(item: dict, **kwargs) -> str:
    """Wrapper to return normalized_answer as string."""
    return str(count_from_item(item, **kwargs))


def run_batch(input_json: str, output_json: str, max_items: int | None = None) -> None:
    preds = []
    for item in stream_json_array(input_json, max_items=max_items):
        if item.get("category") != "count":
            continue
        preds.append({"id": item["id"], "normalized_answer": predict_count(item)})
    Path(output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(output_json).write_text(json.dumps(preds, indent=2))
    print(f"Saved {len(preds)} count predictions to {output_json}")


def main():
    parser = argparse.ArgumentParser(description="Geometry-only count head.")
    parser.add_argument("--input_json", required=True, help="Annotations JSON path.")
    parser.add_argument("--output_json", required=True, help="Where to save predictions.")
    parser.add_argument("--max_items", type=int, default=None, help="Optional limit for debugging.")
    args = parser.parse_args()
    run_batch(args.input_json, args.output_json, max_items=args.max_items)


if __name__ == "__main__":
    main()
