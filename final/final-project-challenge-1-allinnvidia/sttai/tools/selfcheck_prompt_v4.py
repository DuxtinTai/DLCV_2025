#!/usr/bin/env python
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.append(str(SRC))

from codex_pipeline.normalizer import extract_used_regions, normalize_output


def expect(label: str, got, expected) -> None:
    if got != expected:
        raise SystemExit(f"[selfcheck] {label} expected {expected!r}, got {got!r}")


def main() -> None:
    cases = [
        ("ANSWER=left\nUSED_REGIONS=[0,2]", "left_right", "left"),
        ("ANSWER=3\nUSED_REGIONS=[1]", "count", "3"),
        ("ANSWER=2\nUSED_REGIONS=[]", "mcq", "2"),
        ("ANSWER=1.2\nUSED_REGIONS=[0]", "distance", "1.20"),
    ]
    for raw, task, expected in cases:
        result = normalize_output(raw, task)
        expect(f"normalize_output[{task}]", result.normalized_answer, expected)

    whitespace = "  ANSWER = right  \nUSED_REGIONS= [ ]\n"
    result = normalize_output(whitespace, "left_right")
    expect("whitespace", result.normalized_answer, "right")

    extra_lines = "NOTES=ok\nANSWER=4\nUSED_REGIONS=[2,3]\nEXTRA=ignored\n"
    result = normalize_output(extra_lines, "count")
    expect("extra_lines", result.normalized_answer, "4")

    expect("missing_used_regions", extract_used_regions("ANSWER=left"), [])

    print("[selfcheck] prompt_v4 normalizer checks passed")


if __name__ == "__main__":
    main()
