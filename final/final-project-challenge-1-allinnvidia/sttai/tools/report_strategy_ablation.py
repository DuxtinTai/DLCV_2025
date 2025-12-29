#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List


TASK_ORDER = ["left_right", "count", "mcq", "distance"]
STRATEGY_HINTS = {
    "cot": "cot",
    "chain_of_thought": "cot",
    "debate": "debate",
    "verify": "verify",
    "baseline": "baseline",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize strategy ablations.")
    parser.add_argument(
        "--metrics",
        nargs="+",
        required=True,
        help="One or more evaluation metrics JSON files",
    )
    parser.add_argument(
        "--out",
        default="reports/strategy_ablation.md",
        help="Markdown report output path",
    )
    return parser.parse_args()


def load_metrics(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))


def infer_strategy_name(path: Path, metrics: Dict) -> str:
    config = metrics.get("config", {})
    for key in ("strategy", "mode", "log_strategy"):
        if key in config and config[key]:
            return str(config[key])
    pred_path = config.get("pred_jsonl")
    if pred_path:
        pred_name = Path(pred_path).stem
    else:
        pred_name = path.stem
    lower = pred_name.lower()
    for hint, label in STRATEGY_HINTS.items():
        if hint in lower:
            return label
    if lower.startswith("eval_"):
        return lower.replace("eval_", "", 1)
    return pred_name


def build_table(entries: List[Dict]) -> List[str]:
    lines = ["| strategy | overall | left_right | count | mcq | distance |", "| --- | --- | --- | --- | --- | --- |"]
    for entry in entries:
        row = [
            entry["strategy"],
            f"{entry['overall']:.4f}",
            *(f"{entry['per_task'].get(task, 0.0):.4f}" for task in TASK_ORDER),
        ]
        lines.append("| " + " | ".join(row) + " |")
    return lines


def compare_configs(entries: List[Dict]) -> List[str]:
    warnings: List[str] = []
    if not entries:
        return warnings
    keys = ["split", "distance_metric", "distance_tol_rel", "distance_tol_abs"]
    base = entries[0]["config"]
    for entry in entries[1:]:
        mismatched = [key for key in keys if entry["config"].get(key) != base.get(key)]
        if mismatched:
            warnings.append(
                f"- Config mismatch for `{entry['strategy']}` on {', '.join(mismatched)}"
            )
    return warnings


def summarize(entries: List[Dict]) -> List[str]:
    if not entries:
        return ["- No metrics supplied."]
    best = max(entries, key=lambda item: item["overall"])
    lines = [
        f"- Best overall accuracy: `{best['strategy']}` ({best['overall']:.4f}).",
    ]
    if len(entries) > 1:
        sorted_entries = sorted(entries, key=lambda item: item["overall"], reverse=True)
        second = sorted_entries[1]
        diff = best["overall"] - second["overall"]
        lines.append(
            f"- Runner-up: `{second['strategy']}` ({second['overall']:.4f}), "
            f"delta={diff:+.4f}."
        )
    return lines


def main() -> None:
    args = parse_args()
    entries: List[Dict] = []
    for path_str in args.metrics:
        metrics_path = Path(path_str)
        data = load_metrics(metrics_path)
        per_task = data.get("per_task_accuracy", {})
        entry = {
            "strategy": infer_strategy_name(metrics_path, data),
            "overall": data.get("overall_accuracy", 0.0),
            "per_task": per_task,
            "config": data.get("config", {}),
        }
        entries.append(entry)

    if not entries:
        raise SystemExit("No metrics provided for strategy ablation.")

    lines: List[str] = []
    lines.append("# Strategy Ablation")
    lines.append("")
    lines.extend(build_table(entries))
    lines.append("")
    warnings = compare_configs(entries)
    if warnings:
        lines.append("## Warnings")
        lines.extend(warnings)
        lines.append("")
    lines.append("## Interpretation")
    lines.extend(summarize(entries))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    print(f"Wrote strategy ablation report to {out_path}")


if __name__ == "__main__":
    main()
