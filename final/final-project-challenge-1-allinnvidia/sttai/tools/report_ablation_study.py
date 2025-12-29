#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize baseline vs proposal-verify runs for val/test."
    )
    parser.add_argument("--val_baseline", required=True, help="Eval metrics for val baseline")
    parser.add_argument("--val_proposal", required=True, help="Eval metrics for val proposal-verify")
    parser.add_argument("--test_baseline", required=True, help="Eval metrics for test baseline")
    parser.add_argument("--test_proposal", required=True, help="Eval metrics for test proposal-verify")
    parser.add_argument("--out", required=True, help="Markdown output path")
    return parser.parse_args()


def load_metrics(path: str) -> Dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def pick_overall(metrics: Dict) -> Optional[float]:
    for key in ["overall_accuracy", "accuracy_on_predicted", "overall_accuracy_predicted"]:
        value = metrics.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    return None


def format_float(value: Optional[float]) -> str:
    if value is None:
        return "n/a"
    return f"{value:.4f}"


def extract_row(metrics: Dict) -> Dict[str, Optional[float]]:
    per_task = metrics.get("per_task_accuracy", {})
    return {
        "overall": pick_overall(metrics),
        "left_right": per_task.get("left_right"),
        "count": per_task.get("count"),
        "distance": per_task.get("distance"),
        "mcq": per_task.get("mcq"),
    }


def render_table(rows: Dict[str, Dict[str, Optional[float]]]) -> list[str]:
    header = "| Split | Variant | Overall | Left/Right | Count | Distance | MCQ |"
    sep = "| --- | --- | --- | --- | --- | --- | --- |"
    lines = [header, sep]
    for split, variants in rows.items():
        for variant, metrics in variants.items():
            lines.append(
                f"| {split} | {variant} | {format_float(metrics['overall'])} | "
                f"{format_float(metrics['left_right'])} | {format_float(metrics['count'])} | "
                f"{format_float(metrics['distance'])} | {format_float(metrics['mcq'])} |"
            )
    return lines


def main() -> None:
    args = parse_args()
    val_base = load_metrics(args.val_baseline)
    val_prop = load_metrics(args.val_proposal)
    test_base = load_metrics(args.test_baseline)
    test_prop = load_metrics(args.test_proposal)

    rows = {
        "val": {
            "baseline": extract_row(val_base),
            "proposal_verify": extract_row(val_prop),
        },
        "test": {
            "baseline": extract_row(test_base),
            "proposal_verify": extract_row(test_prop),
        },
    }

    lines = [
        "# Ablation Study",
        "",
        "## Overall + Per-task Accuracy",
    ]
    lines.extend(render_table(rows))
    lines.append("")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote report to {args.out}")


if __name__ == "__main__":
    main()
