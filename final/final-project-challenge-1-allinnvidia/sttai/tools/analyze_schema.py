from __future__ import annotations

import argparse
import random
import textwrap
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from common import (
    iter_json_array,
    resolve_split_dir,
    resolve_split_json,
    reservoir_sample,
)


def collect_keys(json_path: Path) -> Tuple[Dict[str, int], int, Optional[str]]:
    keys: Dict[str, int] = {}
    sample_count = 0
    try:
        for sample in iter_json_array(json_path):
            sample_count += 1
            for key in sample.keys():
                keys[key] = keys.get(key, 0) + 1
    except Exception as exc:  # pylint: disable=broad-except
        return keys, sample_count, f"{type(exc).__name__}: {exc}"
    return keys, sample_count, None


def pick_samples(json_path: Path, k: int, seed: int) -> List[dict]:
    rng = random.Random(seed)
    reservoirs: List[dict] = []
    seen = 0
    by_category: Dict[str, dict] = {}
    try:
        for sample in iter_json_array(json_path):
            category = sample.get("category", "unknown")
            if category not in by_category and category != "unknown":
                by_category[category] = sample
            reservoirs, seen = reservoir_sample(
                rng, reservoirs, sample, seen, max(k * 3, k)
            )
    except Exception as exc:  # pylint: disable=broad-except
        raise RuntimeError(f"Failed to sample from {json_path}: {exc}") from exc
    selected: List[dict] = []
    seen_ids = set()
    for cat in sorted(by_category.keys()):
        if len(selected) >= k:
            break
        entry = by_category[cat]
        selected.append(entry)
        seen_ids.add(entry["id"])
    for entry in reservoirs:
        if len(selected) >= k:
            break
        if entry["id"] in seen_ids:
            continue
        selected.append(entry)
        seen_ids.add(entry["id"])
    return selected[:k]


def describe_sample(
    sample: dict,
    split_dir: Path,
) -> str:
    image_name = sample["image"]
    rgb_path = split_dir / "images" / image_name
    depth_name = image_name.replace(".png", "_depth.png")
    depth_path = split_dir / "depths" / depth_name
    question = ""
    question_path = "conversations[0].value"
    conversations = sample.get("conversations", [])
    if conversations:
        question = conversations[0].get("value", "")
    question = question.replace("<image>", "").replace("\n", " ").strip()
    question_preview = (question[:180] + "...") if len(question) > 180 else question
    answer = sample.get("normalized_answer")
    answer_path = "normalized_answer" if answer is not None else "N/A"
    freeform = sample.get("freeform_answer")
    freeform_preview = ""
    if freeform:
        freeform_preview = (
            freeform[:160] + "..." if len(freeform) > 160 else freeform
        )
    rle_regions = sample.get("rle", [])
    region_info = f"{len(rle_regions)} regions; ids = implicit list index"
    return textwrap.dedent(
        f"""
        - sample_id: `{sample.get('id')}` (`category={sample.get('category', 'unknown')}`)
        - image: `{image_name}`
        - RGB path rule: `{rgb_path}`
        - Depth path rule: `{depth_path}`
        - question path: `{question_path}`
        - question preview: {question_preview}
        - GT answer path: `{answer_path}`, value: `{answer}`
        - freeform answer (preview): {freeform_preview or 'N/A'}
        - RLE path: `rle[*].(size, counts)` → {region_info}
        """
    ).strip()


def build_report(args: argparse.Namespace) -> str:
    lines: List[str] = []
    lines.append("# Schema Report")
    lines.append("")
    lines.append("## Top-level keys per split")
    for split in args.splits:
        json_path = resolve_split_json(args.root, split)
        key_counts, sample_count, error = collect_keys(json_path)
        keys_sorted = sorted(key_counts.keys())
        key_list = ", ".join(f"`{k}`" for k in keys_sorted) if keys_sorted else "N/A"
        lines.append(
            f"- `{split}` ({json_path.name}, {sample_count} samples parsed): keys = {key_list}"
        )
        if error:
            lines.append(f"  - parse warning: {error}")
    lines.append("")
    lines.append("## Sample breakdown")
    sample_split = args.sample_split or args.splits[0]
    json_path = resolve_split_json(args.root, sample_split)
    split_dir = resolve_split_dir(args.root, sample_split)
    samples = pick_samples(json_path, args.num_samples, args.seed)
    evidence_lines = []
    for idx, sample in enumerate(samples, 1):
        lines.append(f"### Sample {idx}")
        description = describe_sample(sample, split_dir)
        lines.append(description)
        lines.append("")
        evidence_lines.append(
            f"{sample.get('id')} ({sample.get('category', 'unknown')}) → question @ conversations[0].value"
        )
    lines.append("## Findings")
    lines.append(
        "**Finding**: train/val share identical schemas with GT answers, while test only includes problem statements and RLE masks."
    )
    lines.append("**Evidence**:")
    for ev in evidence_lines[:5]:
        lines.append(f"- {ev}")
    lines.append(
        "**Impact**: Prompt routing and normalizer logic can consume `category` + `normalized_answer` when available and fall back to model predictions on test."
    )
    lines.append(
        "**Decision needed**: confirm whether evaluation will always trust dataset `category` or if we need a backup router when the field is missing."
    )
    return "\n".join(lines).strip() + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dataset schema exploration")
    parser.add_argument("--root", required=True, help="Dataset root directory")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
        help="Splits to inspect",
    )
    parser.add_argument(
        "--sample_split",
        default="val",
        help="Split used for sample snippets",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=5,
        help="Number of samples to include in the report",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for sampling",
    )
    parser.add_argument("--out", required=True, help="Report output path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = build_report(args)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")
    print(f"Wrote schema report to {out_path}")


if __name__ == "__main__":
    main()
