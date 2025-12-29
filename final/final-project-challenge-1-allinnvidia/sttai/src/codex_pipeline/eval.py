from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict


@dataclass
class EvalStats:
    totals: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    correct: Dict[str, int] = field(default_factory=lambda: defaultdict(int))

    def update(self, task_type: str, is_correct: bool) -> None:
        self.totals[task_type] += 1
        if is_correct:
            self.correct[task_type] += 1

    def to_dict(self) -> Dict[str, float]:
        report = {}
        for task, total in self.totals.items():
            if total == 0:
                continue
            report[task] = self.correct[task] / total
        return report

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


def evaluate_sample(task_type: str, pred: str, gt: str) -> bool:
    if task_type in {"left_right", "mcq", "count"}:
        return str(pred) == str(gt)
    if task_type == "distance":
        try:
            pred_val = float(pred)
            gt_val = float(gt)
        except ValueError:
            return False
        tolerance = max(0.1, 0.1 * abs(gt_val))
        return abs(pred_val - gt_val) <= tolerance
    return False
