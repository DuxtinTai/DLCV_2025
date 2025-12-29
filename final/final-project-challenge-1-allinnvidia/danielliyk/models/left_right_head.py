import argparse
import json
from pathlib import Path
from typing import List

from .data_utils import stream_json_array
from .rle_utils import center_of_rle


def predict_left_right_from_rles(rles: List[dict]) -> str:
    """Predict left/right using x-centers of the first two regions."""
    if len(rles) < 2:
        return "left"

    c0 = center_of_rle(rles[0])
    c1 = center_of_rle(rles[1])
    if c0 is None or c1 is None:
        return "left"

    x0, _ = c0
    x1, _ = c1
    return "left" if x0 < x1 else "right"


def run_batch(input_json: str, output_json: str, limit: int | None = None) -> None:
    preds = []
    for idx, item in enumerate(stream_json_array(input_json, max_items=limit)):
        if item.get("category") != "left_right":
            continue
        pred = {
            "id": item["id"],
            "normalized_answer": predict_left_right_from_rles(item["rle"]),
        }
        preds.append(pred)
    Path(output_json).write_text(json.dumps(preds, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Geometry-only left/right head.")
    parser.add_argument("--input_json", required=True, help="Annotations JSON path.")
    parser.add_argument("--output_json", required=True, help="Where to save predictions.")
    parser.add_argument("--max_items", type=int, default=None, help="Optional limit for debugging.")
    args = parser.parse_args()

    run_batch(args.input_json, args.output_json, limit=args.max_items)


if __name__ == "__main__":
    main()
