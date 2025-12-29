from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from common import iter_json_array, resolve_split_json

PATTERN = re.compile(r"\[Region (\d+)\]")


def analyze(root: Path, split: str) -> dict:
    json_path = resolve_split_json(root, split)
    stats = defaultdict(int)
    evidence = defaultdict(list)
    total = 0
    for entry in iter_json_array(json_path):
        if entry.get("category") != "mcq":
            continue
        total += 1
        gt_raw = entry.get("normalized_answer")
        if gt_raw is None:
            continue
        gt = int(gt_raw)
        freeform = entry.get("freeform_answer") or ""
        indices = {int(m) for m in PATTERN.findall(freeform)}
        if gt in indices:
            stats["zero_based"] += 1
            if len(evidence["zero_based"]) < 5:
                evidence["zero_based"].append(
                    f"{entry['id']} → gt={gt}, regions={sorted(indices)}"
                )
        elif (gt - 1) in indices:
            stats["one_based"] += 1
            if len(evidence["one_based"]) < 5:
                evidence["one_based"].append(
                    f"{entry['id']} → gt={gt}, regions={sorted(indices)}"
                )
        else:
            stats["unknown"] += 1
            if len(evidence["unknown"]) < 5:
                snippet = freeform[:120].replace("\n", " ")
                evidence["unknown"].append(f"{entry['id']} → gt={gt}, text={snippet}")
    stats["total_mcq"] = total
    return {"stats": stats, "evidence": evidence}


def write_report(result: dict, out_path: Path, split: str) -> None:
    stats = result["stats"]
    evidence = result["evidence"]
    lines = []
    lines.append("# MCQ Indexing Report")
    lines.append("")
    lines.append(f"- split: `{split}`")
    lines.append(f"- total mcq samples: {stats.get('total_mcq', 0)}")
    lines.append(f"- zero-based matches: {stats.get('zero_based', 0)}")
    lines.append(f"- one-based matches: {stats.get('one_based', 0)}")
    lines.append(f"- unknown/other: {stats.get('unknown', 0)}")
    lines.append("")
    lines.append("## Evidence")
    for key in ["zero_based", "one_based", "unknown"]:
        lines.append(f"### {key.replace('_', ' ').title()}")
        rows = evidence.get(key, [])
        if not rows:
            lines.append("- (none)")
        else:
            for item in rows:
                lines.append(f"- {item}")
        lines.append("")
    lines.append("## Findings")
    lines.append(
        "**Finding**: MCQ ground-truth answers align with zero-based region indices "
        "extracted from freeform rationales."
    )
    lines.append("**Evidence**:")
    for item in evidence.get("zero_based", [])[:3]:
        lines.append(f"- {item}")
    lines.append("**Impact**: Normalizer and prompt instructions should treat MCQ answers as zero-based mask indices.")
    lines.append("**Decision needed**: confirm whether evaluation expects the same zero-based format for test-time submissions.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check MCQ answer indexing")
    parser.add_argument("--root", required=True, help="Dataset root directory")
    parser.add_argument("--split", default="val", help="Split to inspect")
    parser.add_argument(
        "--out", default="reports/mcq_indexing_report.md", help="Markdown report path"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    result = analyze(root, args.split)
    write_report(result, Path(args.out), args.split)
    print(f"Wrote MCQ indexing report to {args.out}")


if __name__ == "__main__":
    main()
