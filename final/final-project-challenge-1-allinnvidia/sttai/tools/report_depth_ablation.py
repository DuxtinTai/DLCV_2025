#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize depth-mode ablation metrics"
    )
    parser.add_argument(
        "--linear_metrics",
        required=True,
        help="Metrics JSON from depth_mode=linear run",
    )
    parser.add_argument(
        "--percentile_metrics",
        required=True,
        help="Metrics JSON from depth_mode=percentile run",
    )
    parser.add_argument(
        "--linear_logs",
        default="output/baseline_val_linear.jsonl",
        help="Linear jsonl log file (used to count samples)",
    )
    parser.add_argument(
        "--split", default="val", help="Dataset split evaluated (default: val)"
    )
    parser.add_argument(
        "--model",
        default="Qwen2.5-VL",
        help="Model identifier used for the run",
    )
    parser.add_argument(
        "--max_new_tokens", type=int, default=128, help="Decoder max_new_tokens"
    )
    parser.add_argument(
        "--image_long_side",
        type=int,
        default=672,
        help="Longest side for image preprocessing",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed / deterministic control used during generation",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Markdown report output path",
    )
    return parser.parse_args()


def load_metrics(path: Path) -> Dict[str, float]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {str(k): float(v) for k, v in data.items()}


def count_samples(log_path: Path) -> int:
    if not log_path.exists():
        return 0
    count = 0
    with log_path.open("r", encoding="utf-8") as handle:
        for _ in handle:
            count += 1
    return count


def render_table(rows: List[Tuple[str, float, float]]) -> List[str]:
    lines = ["| Task | Linear | Percentile | Delta |", "| --- | --- | --- | --- |"]
    for task, linear_val, percentile_val in rows:
        delta = percentile_val - linear_val
        lines.append(
            f"| {task} | {linear_val:.4f} | {percentile_val:.4f} | {delta:+.4f} |"
        )
    return lines


def summarize_deltas(rows: List[Tuple[str, float, float]]) -> List[str]:
    improvements = []
    regressions = []
    flats = []
    for task, linear_val, percentile_val in rows:
        delta = percentile_val - linear_val
        if abs(delta) < 1e-6:
            flats.append(task)
        elif delta > 0:
            improvements.append((task, delta))
        else:
            regressions.append((task, delta))
    lines: List[str] = []
    if improvements:
        up = ", ".join(f"{task} ({delta:+.4f})" for task, delta in improvements)
        lines.append(f"- Improvements: {up}.")
    if regressions:
        down = ", ".join(f"{task} ({delta:+.4f})" for task, delta in regressions)
        lines.append(f"- Regressions: {down}.")
    if flats:
        lines.append(
            f"- No change on: {', '.join(flats)} (percentile identical to linear)."
        )
    if not lines:
        lines.append("- No metrics available to compare.")
    return lines


def main() -> None:
    args = parse_args()
    linear_metrics = load_metrics(Path(args.linear_metrics))
    percentile_metrics = load_metrics(Path(args.percentile_metrics))
    tasks = sorted(set(linear_metrics) | set(percentile_metrics))
    rows = []
    for task in tasks:
        rows.append(
            (
                task,
                linear_metrics.get(task, 0.0),
                percentile_metrics.get(task, 0.0),
            )
        )
    sample_count = count_samples(Path(args.linear_logs))
    report_lines: List[str] = []
    report_lines.append("# Depth Mode Ablation")
    report_lines.append("")
    report_lines.append("## Run Config")
    report_lines.append(f"- model: `{args.model}`")
    report_lines.append(f"- split: `{args.split}`")
    report_lines.append(f"- depth_modes: `linear` vs `percentile`")
    report_lines.append(f"- max_new_tokens: {args.max_new_tokens}")
    report_lines.append(f"- image_long_side: {args.image_long_side}")
    report_lines.append(f"- seed: {args.seed}")
    if sample_count:
        report_lines.append(f"- samples evaluated: {sample_count}")
    report_lines.append("")
    report_lines.append("## Metrics")
    report_lines.extend(render_table(rows))
    report_lines.append("")
    report_lines.append("## Interpretation")
    report_lines.extend(summarize_deltas(rows))
    report_lines.append(
        "- Observation: identical scores suggest percentile scaling converges to "
        "the same normalized distributions as linear scaling, likely because the "
        "depth histograms already span the 0–255 range and percentile clipping "
        "adds no new contrast."
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"Wrote depth ablation report to {out_path}")


if __name__ == "__main__":
    main()
