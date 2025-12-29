#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare baseline vs proposal-verify metrics."
    )
    parser.add_argument("--baseline_metrics", required=True, help="Baseline metrics JSON")
    parser.add_argument(
        "--proposal_metrics",
        required=True,
        help="Proposal-verify metrics JSON",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Markdown report output path",
    )
    return parser.parse_args()


def load_metrics(path: str) -> Optional[Dict[str, Any]]:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def extract_per_task(metrics: Optional[Dict[str, Any]]) -> Dict[str, float]:
    if not metrics:
        return {}
    if "per_task_accuracy" in metrics:
        return {str(k): float(v) for k, v in metrics["per_task_accuracy"].items()}
    # legacy flat dict
    return {str(k): float(v) for k, v in metrics.items() if isinstance(v, (int, float))}


def format_float(value: Optional[float]) -> str:
    if value is None:
        return "n/a"
    return f"{value:.4f}"


def main() -> None:
    args = parse_args()
    baseline = load_metrics(args.baseline_metrics)
    proposal = load_metrics(args.proposal_metrics)
    baseline_task = extract_per_task(baseline)
    proposal_task = extract_per_task(proposal)
    tasks = sorted(set(baseline_task) | set(proposal_task))

    baseline_overall = None if not baseline else baseline.get("overall_accuracy")
    proposal_overall = None if not proposal else proposal.get("overall_accuracy")
    accept_rate = None if not proposal else proposal.get("accept_rate")
    corrected_rate = None if not proposal else proposal.get("corrected_rate")
    per_task_check = {} if not proposal else proposal.get("per_task_check", {})

    lines = [
        "# Proposal Verify Ablation",
        "",
        f"- baseline_metrics: `{args.baseline_metrics}`",
        f"- proposal_metrics: `{args.proposal_metrics}`",
        f"- overall_accuracy (baseline): {format_float(baseline_overall)}",
        f"- overall_accuracy (proposal): {format_float(proposal_overall)}",
        f"- accept_rate: {format_float(accept_rate)}",
        f"- corrected_rate: {format_float(corrected_rate)}",
        "",
        "## Per-task Accuracy",
        "| Task | Baseline | Proposal | Delta |",
        "| --- | --- | --- | --- |",
    ]
    for task in tasks:
        base = baseline_task.get(task)
        prop = proposal_task.get(task)
        delta = None
        if base is not None and prop is not None:
            delta = prop - base
        lines.append(
            f"| {task} | {format_float(base)} | {format_float(prop)} | "
            f"{format_float(delta)} |"
        )

    if per_task_check:
        lines.extend(
            [
                "",
                "## Proposal Check Rates",
                "| Task | Accept | Corrected | Unknown | Accept Rate | Corrected Rate |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for task in tasks:
            stats = per_task_check.get(task, {})
            lines.append(
                f"| {task} | "
                f"{stats.get('accept', 0):.0f} | "
                f"{stats.get('corrected', 0):.0f} | "
                f"{stats.get('unknown', 0):.0f} | "
                f"{format_float(stats.get('accept_rate'))} | "
                f"{format_float(stats.get('corrected_rate'))} |"
            )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote report to {args.out}")


if __name__ == "__main__":
    main()
