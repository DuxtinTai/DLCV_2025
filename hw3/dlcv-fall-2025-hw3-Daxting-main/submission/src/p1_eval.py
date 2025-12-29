#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
P1 evaluation helper: compare golden annotations against predictions and report accuracy.

Usage:
    python3 src/p1_eval.py --golden hw3_data/p1_data/val.json --pred pred.json
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


QUESTION_KEYS = ["question", "prompt", "text"]
IMAGE_KEYS = ["image_source", "image", "img", "image_id", "img_id", "file_name", "filename", "path"]
ANSWER_KEYS = ["answer", "label", "prediction", "predict"]


def load_json_items(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        for key, value in data.items():
            if isinstance(value, list):
                data = value
                break

    if not isinstance(data, list):
        raise ValueError(f"Unsupported annotation format in {path}")

    return data


def find_key(item: Dict[str, Any], candidates: Iterable[str]) -> str:
    for key in candidates:
        if key in item:
            return key
    lower_map = {key.lower(): key for key in item.keys()}
    for candidate in candidates:
        lowered = candidate.lower()
        if lowered in lower_map:
            return lower_map[lowered]
    raise KeyError(f"Missing expected keys {list(candidates)} in item keys {list(item.keys())}")


def normalize_answer(text: str) -> str:
    if text is None:
        return ""
    lowered = text.strip().lower()
    if lowered in {"yes", "y", "true"}:
        return "yes"
    if lowered in {"no", "n", "false"}:
        return "no"
    return lowered


def build_entries(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    for idx, item in enumerate(items):
        try:
            q_key = find_key(item, QUESTION_KEYS)
            i_key = find_key(item, IMAGE_KEYS)
            a_key = find_key(item, ANSWER_KEYS)
        except KeyError as exc:
            raise KeyError(f"Item {idx} missing required key: {exc}") from exc

        entries.append({
            "index": idx,
            "image": str(item[i_key]).strip(),
            "question": str(item[q_key]).strip(),
            "answer": normalize_answer(str(item[a_key])),
            "raw": item
        })
    return entries


def compute_metrics(golden_entries: List[Dict[str, Any]],
                    pred_entries: List[Dict[str, Any]]) -> Dict[str, Any]:
    total_golden = len(golden_entries)
    total_pred = len(pred_entries)
    paired = min(total_golden, total_pred)

    correct = 0
    wrong_examples: List[Dict[str, Any]] = []
    mismatched_pairs: List[Dict[str, Any]] = []

    for idx in range(paired):
        golden = golden_entries[idx]
        pred = pred_entries[idx]

        if (golden["image"], golden["question"]) != (pred["image"], pred["question"]):
            mismatched_pairs.append({
                "index": idx,
                "golden_image": golden["image"],
                "golden_question": golden["question"],
                "pred_image": pred["image"],
                "pred_question": pred["question"]
            })

        if golden["answer"] == pred["answer"]:
            correct += 1
        else:
            wrong_examples.append({
                "index": idx,
                "image": golden["image"],
                "question": golden["question"],
                "golden": golden["answer"],
                "prediction": pred["answer"]
            })

    missing_count = total_golden - paired
    extra_count = total_pred - paired

    accuracy = correct / total_golden if total_golden else 0.0

    return {
        "total_golden": total_golden,
        "total_pred": total_pred,
        "paired": paired,
        "correct": correct,
        "accuracy": accuracy,
        "missing": missing_count,
        "extra": extra_count,
        "wrong_examples": wrong_examples,
        "mismatched_pairs": mismatched_pairs
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Yes/No predictions for P1.")
    parser.add_argument("--golden", required=True, type=Path, help="Path to golden annotation JSON.")
    parser.add_argument("--pred", required=True, type=Path, help="Path to prediction JSON.")
    parser.add_argument("--max_examples", type=int, default=5,
                        help="Maximum number of wrong examples to display.")
    return parser.parse_args()


def main():
    args = parse_args()
    golden_items = load_json_items(args.golden)
    pred_items = load_json_items(args.pred)

    golden_entries = build_entries(golden_items)
    pred_entries = build_entries(pred_items)

    metrics = compute_metrics(golden_entries, pred_entries)

    print(f"Total golden: {metrics['total_golden']}")
    print(f"Total predictions: {metrics['total_pred']}")
    print(f"Correct predictions: {metrics['correct']}")
    print(f"Accuracy: {metrics['accuracy'] * 100:.2f}%")

    if metrics["missing"] > 0:
        print(f"Missing predictions: {metrics['missing']}")

    if metrics["extra"] > 0:
        print(f"Extra predictions: {metrics['extra']}")

    if metrics["mismatched_pairs"]:
        print(f"Mismatched question/image pairs ({len(metrics['mismatched_pairs'])}):")
        for example in metrics["mismatched_pairs"][:args.max_examples]:
            print(f"  Index: {example['index']}")
            print(f"    Golden -> image: {example['golden_image']} | question: {example['golden_question']}")
            print(f"    Pred   -> image: {example['pred_image']} | question: {example['pred_question']}")

    wrong_examples = metrics["wrong_examples"]
    if wrong_examples:
        print(f"Wrong examples ({len(wrong_examples)}):")
        for example in wrong_examples[:args.max_examples]:
            print(f"  Index: {example['index']} | Image: {example['image']}")
            print(f"  Question: {example['question']}")
            print(f"  Golden: {example['golden']} | Prediction: {example['prediction']}")
            print("  ---")


if __name__ == "__main__":
    main()
