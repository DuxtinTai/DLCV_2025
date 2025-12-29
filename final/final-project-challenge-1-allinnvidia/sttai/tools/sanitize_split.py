from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import iter_json_array, resolve_split_json


def sanitize_file(input_path: Path, output_path: Path) -> None:
    """Stream the large JSON array and emit newline-delimited JSON objects."""
    total = 0
    with output_path.open("w", encoding="utf-8") as fout:
        for obj in iter_json_array(input_path, encoding="latin-1"):
            fout.write(json.dumps(obj, ensure_ascii=False))
            fout.write("\n")
            total += 1
    print(f"Sanitized {total} entries to {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sanitize dataset split JSON")
    parser.add_argument("--root", required=True, help="Dataset root directory")
    parser.add_argument("--split", default="train", help="Split name (default: train)")
    parser.add_argument(
        "--output",
        help="Output jsonl path (default: <split>_sanitized.jsonl beside input)",
        default=None,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    in_path = resolve_split_json(root, args.split)
    if args.output:
        out_path = Path(args.output)
    else:
        out_path = in_path.with_name(f"{args.split}_sanitized.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sanitize_file(in_path, out_path)


if __name__ == "__main__":
    main()
