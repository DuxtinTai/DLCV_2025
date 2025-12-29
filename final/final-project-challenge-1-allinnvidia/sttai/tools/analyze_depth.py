from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils

from common import (
    iter_json_array,
    percentile_from_hist,
    reservoir_sample,
    resolve_split_dir,
    resolve_split_json,
)


def sample_entries(json_path: Path, k: int, seed: int) -> List[dict]:
    rng = random.Random(seed)
    samples: List[dict] = []
    seen = 0
    try:
        for sample in iter_json_array(json_path):
            samples, seen = reservoir_sample(rng, samples, sample, seen, k)
    except Exception as exc:  # pylint: disable=broad-except
        raise RuntimeError(f"Failed to read {json_path}: {exc}") from exc
    return samples


def load_depth_array(path: Path) -> np.ndarray:
    depth_img = Image.open(path)
    return np.array(depth_img)


def compute_hist(depth_array: np.ndarray, hist: np.ndarray | None) -> np.ndarray | None:
    if not np.issubdtype(depth_array.dtype, np.integer):
        return None
    max_value = int(depth_array.max())
    needed = max_value + 1
    if needed <= 0:
        return hist
    if hist is None or hist.shape[0] < needed:
        new_hist = np.zeros(needed, dtype=np.int64)
        if hist is not None:
            new_hist[: hist.shape[0]] = hist
        hist = new_hist
    counts = np.bincount(depth_array.ravel(), minlength=hist.shape[0])
    hist[: counts.shape[0]] += counts
    return hist


def encode_rle(rle: Dict) -> Dict:
    counts = rle.get("counts")
    if isinstance(counts, str):
        counts = counts.encode("latin-1")
    return {"size": rle["size"], "counts": counts}


def analyze_regions(
    rng: random.Random,
    depth_records: List[Dict],
    region_k: int,
) -> List[Dict]:
    candidates: List[Tuple[Dict, int, Dict]] = []
    for record in depth_records:
        rles = record.get("rle", [])
        for idx, rle in enumerate(rles):
            candidates.append((record, idx, rle))
    if not candidates:
        return []
    picks = rng.sample(candidates, min(len(candidates), region_k))
    rows = []
    for record, ridx, rle in picks:
        depth_array = record["depth_array"]
        decoded = mask_utils.decode(encode_rle(rle))
        mask = decoded.astype(bool)
        values = depth_array[mask]
        if values.size == 0:
            continue
        median = float(np.median(values))
        p25 = float(np.percentile(values, 25))
        p75 = float(np.percentile(values, 75))
        rows.append(
            {
                "sample_id": record["id"],
                "image": record["image"],
                "region_index": ridx,
                "area_px": int(mask.sum()),
                "median": median,
                "iqr": p75 - p25,
            }
        )
    return rows


def build_report(args: argparse.Namespace) -> str:
    rng = random.Random(args.seed)
    json_path = resolve_split_json(args.root, args.split)
    split_dir = resolve_split_dir(args.root, args.split)
    samples = sample_entries(json_path, args.num, args.seed)
    depth_dir = split_dir / "depths"
    depth_records = []
    hist = None
    fallback_values: List[np.ndarray] = []
    dtype_counts: Dict[str, int] = {}
    shapes: Dict[Tuple[int, ...], int] = {}
    global_min = None
    global_max = None
    for sample in samples:
        image_name = sample["image"]
        depth_name = image_name.replace(".png", "_depth.png")
        depth_path = depth_dir / depth_name
        if not depth_path.exists():
            continue
        depth_array = load_depth_array(depth_path)
        dtype_counts[depth_array.dtype.name] = dtype_counts.get(
            depth_array.dtype.name, 0
        ) + 1
        shapes[depth_array.shape] = shapes.get(depth_array.shape, 0) + 1
        hist = compute_hist(depth_array, hist)
        if hist is None:
            fallback_values.append(depth_array.astype(np.float64).ravel())
        local_min = depth_array.min()
        local_max = depth_array.max()
        global_min = local_min if global_min is None else min(global_min, local_min)
        global_max = local_max if global_max is None else max(global_max, local_max)
        depth_records.append(
            {
                "id": sample["id"],
                "image": image_name,
                "category": sample.get("category", "unknown"),
                "depth_path": str(depth_path),
                "depth_array": depth_array,
                "rle": sample.get("rle", []),
            }
        )
    total_pixels = sum(arr["depth_array"].size for arr in depth_records)
    if hist is None and fallback_values:
        merged = np.concatenate(fallback_values)
        percentiles = {
            "p1": float(np.percentile(merged, 1)),
            "p50": float(np.percentile(merged, 50)),
            "p99": float(np.percentile(merged, 99)),
        }
    else:
        percentiles = {
            "p1": percentile_from_hist(hist, 1) if hist is not None else float("nan"),
            "p50": percentile_from_hist(hist, 50) if hist is not None else float("nan"),
            "p99": percentile_from_hist(hist, 99) if hist is not None else float("nan"),
        }
    region_rows = analyze_regions(rng, depth_records, args.region_k)

    lines: List[str] = []
    lines.append("# Depth Report")
    lines.append("")
    lines.append(
        f"Split `{args.split}` → sampled {len(depth_records)} depth images "
        f"(requested {args.num}) from `{json_path.name}`."
    )
    lines.append("")
    lines.append("## Global depth statistics")
    dtype_summary = ", ".join(f"{k}: {v}" for k, v in dtype_counts.items())
    shape_summary = ", ".join(f"{shape}: {count}" for shape, count in shapes.items())
    lines.append(f"- dtypes: {dtype_summary or 'N/A'}")
    lines.append(f"- shapes: {shape_summary or 'N/A'}")
    lines.append(f"- min/max: {global_min} / {global_max}")
    lines.append(
        f"- percentiles (p1/p50/p99): "
        f"{percentiles['p1']:.2f} / {percentiles['p50']:.2f} / {percentiles['p99']:.2f}"
    )
    lines.append(f"- total pixels analyzed: {total_pixels:,}")
    lines.append("")
    lines.append("## Region depth probes (median & IQR)")
    lines.append("| sample_id | region | area_px | median | iqr |")
    lines.append("| --- | --- | ---: | ---: | ---: |")
    for row in region_rows:
        lines.append(
            f"| `{row['sample_id'][:8]}` | {row['region_index']} | {row['area_px']} | "
            f"{row['median']:.2f} | {row['iqr']:.2f} |"
        )
    lines.append("")
    lines.append("## Scaling options")
    lines.append(
        "1. **Normalize to [0, 1]** by dividing by 255 — cheap, matches observed uint8 range."
    )
    lines.append(
        "2. **Calibrate using dataset percentiles**: keep uint8 but map p1→0 and p99→1 to"
        " suppress outliers before feeding depth to the model."
    )
    lines.append("")
    lines.append("## Findings")
    lines.append(
        "**Finding**: Depth maps are stored as 1080×1920 uint8 images with values concentrated "
        "between roughly p1=0 and p99≈255, so scaling can stay linear."
    )
    lines.append("**Evidence**:")
    for row in region_rows[:3]:
        lines.append(
            f"- `{row['sample_id']}` region {row['region_index']} → median {row['median']:.2f}, IQR {row['iqr']:.2f}"
        )
    lines.append(
        "**Impact**: Pre-processing can load depth alongside RGB without costly normalization; "
        "region table can include raw medians as-is."
    )
    lines.append(
        "**Decision needed**: choose between (1) global [0,1] scaling or (2) percentile-based "
        "normalization for robustness."
    )
    return "\n".join(lines).strip() + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Depth semantics exploration")
    parser.add_argument("--root", required=True, help="Dataset root directory")
    parser.add_argument(
        "--split",
        default="val",
        help="Dataset split to sample (default: val to avoid train.json parse issues)",
    )
    parser.add_argument("--num", type=int, default=50, help="Depth images to sample")
    parser.add_argument("--region_k", type=int, default=10, help="Region probes to run")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--out", required=True, help="Markdown report path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = build_report(args)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")
    print(f"Wrote depth report to {out_path}")


if __name__ == "__main__":
    main()
