#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare before/after metrics for v4-plus changes."
    )
    parser.add_argument("--before_jsonl", default="", help="Baseline prediction jsonl")
    parser.add_argument("--after_jsonl", required=True, help="V4+ prediction jsonl")
    parser.add_argument("--before_metrics", default="", help="Metrics JSON for baseline")
    parser.add_argument("--after_metrics", required=True, help="Metrics JSON for v4+ run")
    parser.add_argument(
        "--out",
        default="reports/compare_v4_plus.md",
        help="Markdown report output",
    )
    return parser.parse_args()


def load_metrics(path_str: str) -> Optional[Dict[str, Any]]:
    if not path_str:
        return None
    path = Path(path_str)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def parse_fail_counts(path_str: str) -> Optional[Tuple[int, int]]:
    if not path_str:
        return None
    path = Path(path_str)
    if not path.exists():
        return None
    total = 0
    fail = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            total += 1
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                fail += 1
                continue
            status = str(payload.get("parse_status", "")).strip().lower()
            if status in {"regex_fail", "json_bad"}:
                fail += 1
    return total, fail


def extract_metrics(metrics: Optional[Dict[str, Any]]) -> Dict[str, Optional[float]]:
    if not metrics:
        return {
            "overall": None,
            "count": None,
            "distance": None,
        }
    per_task = metrics.get("per_task_accuracy", {}) if isinstance(metrics, dict) else {}
    return {
        "overall": metrics.get("overall_accuracy"),
        "count": per_task.get("count"),
        "distance": per_task.get("distance"),
    }


def fmt(value: Optional[float]) -> str:
    if value is None:
        return "n/a"
    return f"{value:.4f}"


def fmt_count(value: Optional[Tuple[int, int]]) -> str:
    if value is None:
        return "n/a"
    total, fail = value
    if total == 0:
        return f"{fail}/0"
    return f"{fail}/{total} ({fail/total:.2%})"


def main() -> None:
    args = parse_args()
    before_metrics = load_metrics(args.before_metrics)
    after_metrics = load_metrics(args.after_metrics)
    before_scores = extract_metrics(before_metrics)
    after_scores = extract_metrics(after_metrics)
    before_parse = parse_fail_counts(args.before_jsonl)
    after_parse = parse_fail_counts(args.after_jsonl)

    lines = [
        "# V4+ Comparison Report",
        "",
        f"- before_jsonl: `{args.before_jsonl or 'n/a'}`",
        f"- after_jsonl: `{args.after_jsonl}`",
        f"- before_metrics: `{args.before_metrics or 'n/a'}`",
        f"- after_metrics: `{args.after_metrics}`",
        "",
        "| Metric | Before | After |",
        "| --- | --- | --- |",
        f"| overall_accuracy | {fmt(before_scores['overall'])} | {fmt(after_scores['overall'])} |",
        f"| count_accuracy | {fmt(before_scores['count'])} | {fmt(after_scores['count'])} |",
        f"| distance_acc10 | {fmt(before_scores['distance'])} | {fmt(after_scores['distance'])} |",
        f"| parse_fail | {fmt_count(before_parse)} | {fmt_count(after_parse)} |",
        "",
    ]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote report to {out_path}")


if __name__ == "__main__":
    main()
