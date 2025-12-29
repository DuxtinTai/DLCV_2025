#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple


REQUIRED_SECTIONS = [
    "TASK_TYPE=",
    "Q=",
    "REGIONS:",
    "HINTS=",
    "OUTPUT:",
    "IMAGES=RGB,DEPTH",
]
OUTPUT_SUBSTRINGS = [
    "ANSWER=<value>",
    "USED_REGIONS=[i,j,...]",
    "Do not add spaces around the =.",
]
IMAGE_MARKERS = ["IMAGES=RGB,DEPTH"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Lint prompt files against prompt_v4 contract")
    parser.add_argument("--samples_dir", default="samples", help="Directory containing per-sample folders")
    parser.add_argument("--prompt_contract", default="prompt_v3.md", help="Prompt contract markdown file")
    parser.add_argument("--out", default="reports/prompt_contract_report.md", help="Report output path")
    return parser.parse_args()


def read_prompt(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def check_sections(text: str) -> Tuple[bool, str]:
    positions = []
    for section in REQUIRED_SECTIONS:
        idx = text.find(section)
        if idx == -1:
            return False, f"missing section {section}"
        positions.append(idx)
    for earlier, later in zip(positions, positions[1:]):
        if earlier >= later:
            return False, "sections out of order"
    return True, ""


def check_output_constraints(text: str) -> Tuple[bool, str]:
    missing = [snippet for snippet in OUTPUT_SUBSTRINGS if snippet not in text]
    if missing:
        return False, f"missing output constraint(s): {', '.join(missing)}"
    return True, ""


def check_images(text: str) -> Tuple[bool, str]:
    missing = [marker for marker in IMAGE_MARKERS if marker not in text]
    if missing:
        return False, f"missing image marker(s): {', '.join(missing)}"
    return True, ""


def lint_prompts(samples_dir: Path) -> Dict:
    sample_dirs = sorted([path for path in samples_dir.iterdir() if path.is_dir()])
    total = 0
    pass_total = 0
    check_names = ["section_order", "output_constraints", "images_block"]
    per_check = {name: {"pass": 0, "fail": 0} for name in check_names}
    fail_examples: List[Dict] = []

    for sample_dir in sample_dirs:
        prompt_path = sample_dir / "prompt.txt"
        if not prompt_path.exists():
            continue
        total += 1
        text = read_prompt(prompt_path)
        sample_id = sample_dir.name
        sample_fail_reasons: List[str] = []

        ok_sections, msg_sections = check_sections(text)
        _bump(per_check["section_order"], ok_sections)
        if not ok_sections:
            sample_fail_reasons.append(msg_sections)

        ok_output, msg_output = check_output_constraints(text)
        _bump(per_check["output_constraints"], ok_output)
        if not ok_output:
            sample_fail_reasons.append(msg_output)

        ok_images, msg_images = check_images(text)
        _bump(per_check["images_block"], ok_images)
        if not ok_images:
            sample_fail_reasons.append(msg_images)

        if not sample_fail_reasons:
            pass_total += 1
        elif len(fail_examples) < 3:
            fail_examples.append(
                {
                    "sample_id": sample_id,
                    "reasons": sample_fail_reasons,
                    "excerpt": text[:200].replace("\n", " "),
                }
            )

    return {
        "total": total,
        "passed": pass_total,
        "failed": total - pass_total,
        "per_check": per_check,
        "examples": fail_examples,
    }


def _bump(counter: Dict[str, int], is_pass: bool) -> None:
    if is_pass:
        counter["pass"] += 1
    else:
        counter["fail"] += 1


def write_report(result: Dict, prompt_contract: Path, out_path: Path) -> None:
    lines: List[str] = []
    lines.append("# Prompt Contract Report")
    lines.append("")
    lines.append(f"- Contract file: `{prompt_contract}`")
    lines.append(f"- Prompts scanned: {result['total']}")
    lines.append(f"- Pass count: {result['passed']}")
    lines.append(f"- Fail count: {result['failed']}")
    lines.append("")
    lines.append("## Check Summary")
    lines.append("| Check | Pass | Fail |")
    lines.append("| --- | --- | --- |")
    for name, stats in result["per_check"].items():
        lines.append(f"| {name} | {stats['pass']} | {stats['fail']} |")
    lines.append("")
    lines.append("## Failing Examples")
    if result["examples"]:
        for example in result["examples"]:
            reasons = "; ".join(example["reasons"])
            lines.append(f"- `{example['sample_id']}` → {reasons}")
            lines.append(f"  - excerpt: {example['excerpt']}...")
    else:
        lines.append("- (none)")
    lines.append("")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    samples_dir = Path(args.samples_dir)
    if not samples_dir.exists():
        raise SystemExit(f"Samples directory not found: {samples_dir}")
    result = lint_prompts(samples_dir)
    write_report(result, Path(args.prompt_contract), Path(args.out))
    print(f"Wrote prompt contract report to {args.out}")


if __name__ == "__main__":
    main()
