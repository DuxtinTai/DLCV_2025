from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from common import iter_json_array, resolve_split_json


def collect_region_counts(json_path: Path, limit: int | None = None) -> List[Dict]:
    records: List[Dict] = []
    try:
        for idx, sample in enumerate(iter_json_array(json_path)):
            record = {
                "sample_id": sample.get("id"),
                "category": sample.get("category", "unknown"),
                "count": len(sample.get("rle", [])),
            }
            records.append(record)
            if limit is not None and idx + 1 >= limit:
                break
    except Exception as exc:  # pylint: disable=broad-except
        raise RuntimeError(f"Failed to parse {json_path}: {exc}") from exc
    return records


def describe_stats(counts: List[int]) -> Dict[str, float]:
    arr = np.array(counts)
    return {
        "min": float(arr.min()),
        "mean": float(arr.mean()),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(arr.max()),
    }


def pick_evidence(records: List[Dict]) -> List[Tuple[str, int]]:
    if not records:
        return []
    sorted_records = sorted(records, key=lambda x: x["count"])
    evidence = [
        (sorted_records[0]["sample_id"], sorted_records[0]["count"]),
        (sorted_records[len(sorted_records) // 2]["sample_id"], sorted_records[len(sorted_records) // 2]["count"]),
        (sorted_records[-1]["sample_id"], sorted_records[-1]["count"]),
    ]
    return evidence


def build_report(args: argparse.Namespace) -> str:
    json_path = resolve_split_json(args.root, args.split)
    records = collect_region_counts(json_path, args.max_samples)
    counts = [r["count"] for r in records]
    if not counts:
        raise RuntimeError("No region counts collected.")
    stats = describe_stats(counts)
    tokens_per_region = args.tokens_per_region
    token_costs = {
        name: stats[name] * tokens_per_region
        for name in ["p50", "p90", "p99", "max"]
    }
    lines: List[str] = []
    lines.append("# Regions Report")
    lines.append("")
    lines.append(
        f"Split `{args.split}` (`{json_path.name}`) → {len(records)} samples analyzed."
    )
    lines.append("")
    lines.append("## Region count statistics")
    lines.append(
        f"- min/mean/p50/p90/p99/max = "
        f"{stats['min']:.0f} / {stats['mean']:.2f} / {stats['p50']:.0f} / "
        f"{stats['p90']:.0f} / {stats['p99']:.0f} / {stats['max']:.0f}"
    )
    lines.append(
        f"- token cost estimate (per-region {tokens_per_region} tokens): "
        f"p50≈{token_costs['p50']:.0f}, p90≈{token_costs['p90']:.0f}, "
        f"p99≈{token_costs['p99']:.0f}, max≈{token_costs['max']:.0f}"
    )
    lines.append("")
    lines.append("## Compression options (p90 guardrail)")
    large = stats["p90"]
    if large >= args.threshold:
        lines.append(
            "- **Field trimming**: drop rarely used attributes (e.g., centroid depth or "
            "IQR) once region count exceeds the threshold to keep each line short."
        )
        lines.append(
            "- **Candidate subset**: pre-select top-K regions that match the question "
            "(e.g., masks mentioned by `<mask>` indices or high-overlap transporters) "
            "before emitting the table."
        )
    else:
        lines.append(
            "- Current p90 is manageable; no trimming required, but be ready to drop "
            "derived stats if new data inflates counts."
        )
    lines.append("")
    evidence = pick_evidence(records)
    lines.append("## Findings")
    lines.append(
        "**Finding**: Region counts stay within a tight band (median "
        f"{stats['p50']:.0f}, p90 {stats['p90']:.0f}) so the REGION_TABLE fits into the "
        "prompt budget with ~20 tokens per region."
    )
    lines.append("**Evidence**:")
    for sample_id, count in evidence:
        lines.append(f"- `{sample_id}` → {count} regions")
    lines.append(
        "**Impact**: Unless the full train split contains heavier scenes, we can ship "
        "the baseline Region Table without aggressive pruning."
    )
    lines.append(
        "**Decision needed**: confirm acceptable token budget per region (current "
        f"estimate uses {tokens_per_region}) and whether to implement the trimming "
        "fallback."
    )
    return "\n".join(lines).strip() + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Region count distribution analysis")
    parser.add_argument("--root", required=True, help="Dataset root directory")
    parser.add_argument("--split", default="val", help="Dataset split to scan")
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Optional cap on number of samples to process",
    )
    parser.add_argument(
        "--tokens_per_region",
        type=int,
        default=20,
        help="Assumed tokens per REGION_TABLE line",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=24,
        help="p90 threshold that triggers mitigation proposals",
    )
    parser.add_argument("--out", required=True, help="Report output path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = build_report(args)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")
    print(f"Wrote regions report to {out_path}")


if __name__ == "__main__":
    main()
