#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pycocotools.mask as mask_utils

from common import iter_json_array, resolve_split_json
from sanitize_split import sanitize_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check RLE semantics before/after sanitization")
    parser.add_argument("--root", required=True, help="Dataset root")
    parser.add_argument("--split", default="train_sample", help="Split to sample (default: train_sample)")
    parser.add_argument("--k", type=int, default=50, help="Samples to compare")
    parser.add_argument("--seed", type=int, default=0, help="Sampling seed")
    parser.add_argument("--out", default="reports/sanitize_regression.md", help="Report output path")
    parser.add_argument(
        "--sanitized_jsonl",
        default=None,
        help="Path to sanitized jsonl; if missing, will be created next to original file",
    )
    return parser.parse_args()


def reservoir_sample(path: Path, k: int, seed: int) -> List[dict]:
    rng = random.Random(seed)
    samples: List[dict] = []
    seen = 0
    for entry in iter_json_array(path):
        seen += 1
        if len(samples) < k:
            samples.append(entry)
        else:
            idx = rng.randint(0, seen - 1)
            if idx < k:
                samples[idx] = entry
    return samples


def ensure_sanitized(
    original_path: Path,
    sanitized_path: Optional[Path],
    split: str,
) -> Path:
    if sanitized_path is None:
        sanitized_path = Path("output") / f"{split}_sanitized.jsonl"
    sanitized_path = Path(sanitized_path)
    if not sanitized_path.exists():
        sanitized_path.parent.mkdir(parents=True, exist_ok=True)
        sanitize_file(original_path, sanitized_path)
    return sanitized_path


def load_sanitized_entries(path: Path, sample_ids: set[str]) -> Dict[str, dict]:
    mapping: Dict[str, dict] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            sid = entry.get("id")
            if sid in sample_ids:
                mapping[sid] = entry
            if len(mapping) == len(sample_ids):
                break
    return mapping


def decode_area(rle: Optional[dict]) -> Tuple[bool, Optional[int]]:
    if not rle:
        return False, None
    counts = rle.get("counts")
    if isinstance(counts, str):
        counts = counts.encode("latin-1")
    try:
        encoded = {"counts": counts, "size": rle["size"]}
        mask = mask_utils.decode(encoded)
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        return True, int(mask.sum())
    except Exception:
        return False, None


def compare_samples(original: List[dict], sanitized_map: Dict[str, dict]) -> Dict:
    total_regions = 0
    decode_before_ok = 0
    decode_after_ok = 0
    exact_matches = 0
    diffs: List[dict] = []

    for entry in original:
        sid = entry["id"]
        sanitized_entry = sanitized_map.get(sid)
        before_regions = entry.get("rle", [])
        after_regions = sanitized_entry.get("rle", []) if sanitized_entry else []
        max_len = max(len(before_regions), len(after_regions))
        for idx in range(max_len):
            total_regions += 1
            before_rle = before_regions[idx] if idx < len(before_regions) else None
            after_rle = after_regions[idx] if idx < len(after_regions) else None
            before_ok, before_area = decode_area(before_rle)
            after_ok, after_area = decode_area(after_rle)
            if before_ok:
                decode_before_ok += 1
            if after_ok:
                decode_after_ok += 1
            if before_ok and after_ok and before_area == after_area:
                exact_matches += 1
            else:
                if len(diffs) < 5:
                    diffs.append(
                        {
                            "sample_id": sid,
                            "region": idx,
                            "before_ok": before_ok,
                            "after_ok": after_ok,
                            "before_area": before_area,
                            "after_area": after_area,
                        }
                    )

    return {
        "total_regions": total_regions,
        "decode_before_ok": decode_before_ok,
        "decode_after_ok": decode_after_ok,
        "exact_matches": exact_matches,
        "diffs": diffs,
    }


def write_report(
    args: argparse.Namespace,
    sampled: List[dict],
    comparison: Dict,
    sanitized_path: Path,
) -> None:
    total_regions = comparison["total_regions"]
    before_rate = (
        comparison["decode_before_ok"] / total_regions * 100 if total_regions else 0
    )
    after_rate = (
        comparison["decode_after_ok"] / total_regions * 100 if total_regions else 0
    )
    match_rate = (
        comparison["exact_matches"] / total_regions * 100 if total_regions else 0
    )
    safe = comparison["exact_matches"] == total_regions
    lines: List[str] = []
    lines.append("# Sanitizer Regression Report")
    lines.append("")
    lines.append(f"- split: `{args.split}`")
    lines.append(f"- original json: `{resolve_split_json(Path(args.root), args.split)}`")
    lines.append(f"- sanitized jsonl: `{sanitized_path}`")
    lines.append(f"- samples analyzed: {len(sampled)}")
    lines.append(f"- regions compared: {total_regions}")
    lines.append("")
    lines.append("## Decode success rates")
    lines.append(
        f"- original: {comparison['decode_before_ok']}/{total_regions} ({before_rate:.2f}%)"
    )
    lines.append(
        f"- sanitized: {comparison['decode_after_ok']}/{total_regions} ({after_rate:.2f}%)"
    )
    lines.append("")
    lines.append(
        f"## Exact area matches: {comparison['exact_matches']}/{total_regions} ({match_rate:.2f}%)"
    )
    lines.append("")
    lines.append("## Example diffs")
    if comparison["diffs"]:
        for diff in comparison["diffs"]:
            lines.append(
                f"- `{diff['sample_id']}` region {diff['region']} → "
                f"before_ok={diff['before_ok']} area={diff['before_area']}, "
                f"after_ok={diff['after_ok']} area={diff['after_area']}"
            )
    else:
        lines.append("- (none)")
    lines.append("")
    conclusion = (
        "Sanitization is semantic-safe (all areas match)."
        if safe
        else "Sanitization is NOT semantic-safe; see diffs above."
    )
    lines.append(f"**Conclusion**: {conclusion}")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote sanitize regression report to {out_path}")


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    original_path = resolve_split_json(root, args.split)
    samples = reservoir_sample(original_path, args.k, args.seed)
    sample_ids = {entry["id"] for entry in samples}
    sanitized_path = ensure_sanitized(
        original_path,
        Path(args.sanitized_jsonl) if args.sanitized_jsonl else None,
        args.split,
    )
    sanitized_map = load_sanitized_entries(sanitized_path, sample_ids)
    comparison = compare_samples(samples, sanitized_map)
    write_report(args, samples, comparison, sanitized_path)


if __name__ == "__main__":
    main()
