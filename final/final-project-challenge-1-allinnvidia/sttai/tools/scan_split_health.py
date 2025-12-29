#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pycocotools.mask as mask_utils
from PIL import ImageFile

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.append(str(SRC))
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from codex_pipeline.config import RunConfig
from codex_pipeline.dataset import Sample, iter_samples
from codex_pipeline.depth import load_depth, load_rgb, normalize_depth
from codex_pipeline.regions import RegionFeature
from common import reservoir_sample

ImageFile.LOAD_TRUNCATED_IMAGES = True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scan dataset split health.")
    parser.add_argument("--root", required=True, help="Dataset root")
    parser.add_argument("--split", required=True, help="Split name")
    parser.add_argument("--max_samples", type=int, default=1000, help="Samples to scan")
    parser.add_argument("--seed", type=int, default=0, help="Sampling seed")
    parser.add_argument(
        "--out",
        default="reports/split_health_report.md",
        help="Markdown report output",
    )
    parser.add_argument(
        "--out_json",
        default="reports/split_health_report.json",
        help="JSON report output",
    )
    return parser.parse_args()


def decode_mask(rle: dict) -> np.ndarray:
    counts = rle.get("counts")
    if isinstance(counts, str):
        counts = counts.encode("latin-1")
    encoded = {"size": rle.get("size"), "counts": counts}
    mask = mask_utils.decode(encoded)
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    return mask.astype(bool)


def compute_features(masks: List[np.ndarray], depth_norm: np.ndarray) -> List[RegionFeature]:
    features: List[RegionFeature] = []
    for idx, mask in enumerate(masks):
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
            if region_depth.size > 1:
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


def check_sample(sample: Sample, config: RunConfig) -> Optional[Tuple[str, str]]:
    try:
        load_rgb(sample.rgb_path)
    except FileNotFoundError as exc:
        return "missing_rgb", str(exc)
    except Exception as exc:  # pylint: disable=broad-except
        return "rgb_decode_error", str(exc)
    try:
        depth_raw = load_depth(sample.depth_path)
    except FileNotFoundError as exc:
        return "missing_depth", str(exc)
    except Exception as exc:  # pylint: disable=broad-except
        return "depth_decode_error", str(exc)
    try:
        depth_norm, _ = normalize_depth(depth_raw, config)
    except Exception as exc:  # pylint: disable=broad-except
        return "depth_normalize_error", str(exc)
    masks: List[np.ndarray] = []
    try:
        for rle in sample.rles:
            masks.append(decode_mask(rle))
    except Exception as exc:  # pylint: disable=broad-except
        return "rle_decode_error", str(exc)
    try:
        compute_features(masks, depth_norm)
    except Exception as exc:  # pylint: disable=broad-except
        return "region_feature_error", str(exc)
    if not sample.question:
        return "question_missing", "empty question"
    if sample.normalized_answer is None and sample.freeform_answer is None:
        return "gt_missing", "no normalized/freeform answer"
    return None


def reservoir_select(
    root: Path,
    split: str,
    max_samples: int,
    seed: int,
) -> List[Sample]:
    rng = random.Random(seed)
    selected: List[Sample] = []
    seen = 0
    unlimited = max_samples is None or max_samples <= 0
    for sample in iter_samples(root, split, max_samples=None):
        if unlimited:
            selected.append(sample)
            continue
        selected, seen = reservoir_sample(rng, selected, sample, seen, max_samples)
    return selected if unlimited else selected[: max_samples]


def write_reports(
    args: argparse.Namespace,
    scanned: int,
    failures: Dict[str, int],
    examples: List[Dict[str, str]],
) -> None:
    md_lines = [
        "# Split Health Report",
        "",
        f"- split: `{args.split}`",
        f"- samples_scanned: {scanned}",
        f"- failing_samples: {sum(failures.values())}",
    ]
    if failures:
        md_lines.append("")
        md_lines.append("## Failure Summary")
        md_lines.append("| failure_type | count | rate |")
        md_lines.append("| --- | --- | --- |")
        for failure_type, count in sorted(failures.items(), key=lambda x: x[1], reverse=True):
            rate = count / scanned if scanned else 0.0
            md_lines.append(f"| {failure_type} | {count} | {rate:.4f} |")
    else:
        md_lines.append("")
        md_lines.append("## Failure Summary")
        md_lines.append("- None (all sampled entries healthy).")
    md_lines.append("")
    md_lines.append("## Example Failures")
    if examples:
        for entry in examples[:20]:
            md_lines.append(
                f"- `{entry['sample_id']}` — {entry['failure_type']}: {entry['message']}"
            )
    else:
        md_lines.append("- (no failing examples captured)")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(md_lines).strip() + "\n", encoding="utf-8")

    json_report = {
        "split": args.split,
        "samples_scanned": scanned,
        "failure_counts": failures,
        "examples": examples[:20],
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(json_report, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    samples = reservoir_select(root, args.split, args.max_samples, args.seed)
    config = RunConfig(data_root=root)
    failure_counts: Counter[str] = Counter()
    example_entries: List[Dict[str, str]] = []
    for sample in samples:
        result = check_sample(sample, config)
        if result is None:
            continue
        failure_type, message = result
        failure_counts[failure_type] += 1
        if len(example_entries) < 20:
            example_entries.append(
                {"sample_id": sample.sample_id, "failure_type": failure_type, "message": message}
            )
    write_reports(args, len(samples), dict(failure_counts), example_entries)


if __name__ == "__main__":
    main()
