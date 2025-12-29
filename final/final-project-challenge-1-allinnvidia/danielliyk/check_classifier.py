"""
Quick check for the question classifier: reports overall/per-class accuracy and
shows misrouted samples (e.g., count questions predicted as other categories).

Example:
  python check_classifier.py \
    --json DLCV_Final1/val.json \
    --classifier models/question_classifier_attn_full.pt
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

import torch

from models.data_utils import stream_json_array
from models.question_classifier import load_classifier, predict_question


def get_question(item: Dict) -> str:
    for turn in item.get("conversations", []):
        if turn.get("from") == "human":
            return turn.get("value", "")
    return ""


def summarize(
    items: List[Tuple[str, str, str]],
    keep_mistakes: int,
    model,
    vocab: List[str],
    label_to_idx: Dict[str, int],
) -> None:
    """Print accuracy stats and a few misclassified examples per class."""
    idx_to_label = {v: k for k, v in label_to_idx.items()}
    classes = sorted(idx_to_label.values())
    confusion = defaultdict(Counter)
    per_class_tot = Counter()
    correct = 0
    mistakes = defaultdict(list)  # actual -> list of (id, pred, text)

    for item_id, question, actual in items:
        pred = predict_question(model, vocab, label_to_idx, question)
        confusion[actual][pred] += 1
        per_class_tot[actual] += 1
        if pred == actual:
            correct += 1
        else:
            if len(mistakes[actual]) < keep_mistakes:
                mistakes[actual].append((item_id, pred, question))

    total = len(items)
    overall = correct / total * 100 if total else 0.0
    print(f"Total: {correct}/{total} = {overall:.2f}%")
    print("\nPer-class accuracy:")
    for cls in classes:
        tot = per_class_tot[cls]
        if tot == 0:
            print(f"  {cls}: no samples")
            continue
        cor = confusion[cls][cls]
        acc = cor / tot * 100
        print(f"  {cls}: {cor}/{tot} = {acc:.2f}%")

    print("\nConfusion (actual -> predicted counts):")
    for cls in classes:
        row = confusion[cls]
        if not row:
            continue
        parts = [f"{pred}:{row[pred]}" for pred in classes if row[pred] > 0]
        print(f"  {cls}: " + ", ".join(parts))

    print("\nMisclassified examples (truncated):")
    for cls in classes:
        if not mistakes[cls]:
            continue
        print(f"\n  Actual {cls}, showing up to {keep_mistakes} mistakes:")
        for item_id, pred, text in mistakes[cls]:
            preview = text.replace("\n", " ")[:200]
            print(f"    id={item_id} pred={pred} | {preview}")


def main():
    parser = argparse.ArgumentParser(description="Check question classifier routing accuracy.")
    parser.add_argument("--json", default="DLCV_Final1/val.json", help="Annotations JSON with category labels.")
    parser.add_argument(
        "--classifier",
        default="models/question_classifier_attn_full.pt",
        help="Path to trained question classifier checkpoint.",
    )
    parser.add_argument("--max_items", type=int, default=None, help="Limit items for quick check.")
    parser.add_argument(
        "--keep_mistakes",
        type=int,
        default=30,
        help="Max mistakes to show per class for inspection.",
    )
    args = parser.parse_args()

    model, vocab, label_to_idx, _, _ = load_classifier(args.classifier)
    model.eval()
    torch.set_grad_enabled(False)

    items: List[Tuple[str, str, str]] = []
    for item in stream_json_array(args.json, max_items=args.max_items):
        q = get_question(item)
        cat = item.get("category", "")
        items.append((item.get("id", ""), q, cat))

    summarize(items, args.keep_mistakes, model, vocab, label_to_idx)


if __name__ == "__main__":
    main()
