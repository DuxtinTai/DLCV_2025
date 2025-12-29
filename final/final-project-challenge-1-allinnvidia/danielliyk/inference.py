import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image
import math

from models.data_utils import load_samples, stream_json_array
from models.count_head import predict_count
from models.count_resnet import load_count_resnet, predict_count_resnet
from models.distance_resnet import load_distance_resnet, predict_distance_resnet
from models.left_right_head import predict_left_right_from_rles
from models.mcq_geo_head import predict_mcq_geo
from models.mcq_resnet import MCQResnetHead, predict_mcq_resnet, RULE_TYPES
try:
    from models.mcq_relation_anchor import RelAnchorModel, REL_LABELS, ANCHOR_LABELS
except ImportError:
    RelAnchorModel = None
    REL_LABELS = []
    ANCHOR_LABELS = []
from models.question_classifier import load_classifier, predict_question
from models.mcq_geo_head import mask_stats
try:
    from transformers import DistilBertTokenizerFast
except Exception:
    DistilBertTokenizerFast = None


def load_distil_tokenizer(model_name: str):
    """Best-effort DistilBERT tokenizer loader; returns None if unavailable."""
    if DistilBertTokenizerFast is None:
        return None
    try:
        return DistilBertTokenizerFast.from_pretrained(model_name)
    except Exception as exc:
        print(f"Warning: failed to load DistilBert tokenizer ({exc}); proceeding without tokenizer.")
        return None


def get_question(item: Dict) -> str:
    """Extract the first human turn as the question text."""
    for turn in item.get("conversations", []):
        if turn.get("from") == "human":
            return turn.get("value", "")
    return ""


def route_item(
    item: Dict,
    model,
    vocab: List[str],
    label_to_idx: Dict[str, int],
    mcq_model=None,
    mcq_image_root: Optional[Path] = None,
    mcq_depth_root: Optional[Path] = None,
    mcq_img_size: int = 224,
    relation_model=None,
    relation_tokenizer=None,
    rel_anchor_model=None,
    rel_anchor_vocab=None,
    rel_anchor_max_len: int = 64,
    bert_anchor_model=None,
    bert_anchor_tokenizer=None,
    bert_rel_list=None,
    bert_anchor_max_len: int = 128,
    count_model=None,
    count_tokenizer=None,
    count_image_root: Optional[Path] = None,
    count_img_size: int = 224,
    count_max_buffers: int = 6,
    count_max_pallets: int = 12,
    distance_model=None,
    distance_small_model=None,
    distance_image_root: Optional[Path] = None,
    distance_img_size: int = 224,
    distance_small_threshold: float = 3.0,
    device: Optional[torch.device] = None,
) -> Optional[Dict[str, str]]:
    """Classify a sample and dispatch to the corresponding head."""
    question = get_question(item)
    pred_cat = predict_question(model, vocab, label_to_idx, question)

    if pred_cat == "left_right":
        answer = predict_left_right_from_rles(item["rle"])
    elif pred_cat == "mcq":
        forced_relation = None
        forced_anchor = None
        if bert_anchor_model and bert_anchor_tokenizer and bert_rel_list:
            inputs = bert_anchor_tokenizer(question, return_tensors="pt", truncation=True, max_length=bert_anchor_max_len).to(
                bert_anchor_model.device
            )
            with torch.no_grad():
                rel_logits, anchor_logits = bert_anchor_model(**inputs)
                rel_idx = int(rel_logits.argmax(dim=1).item())
                anchor_idx = int(anchor_logits.argmax(dim=1).item())
            forced_relation = bert_rel_list[rel_idx] if 0 <= rel_idx < len(bert_rel_list) else None
            forced_anchor = anchor_idx
        elif rel_anchor_model and rel_anchor_vocab:
            # lightweight relation+anchor classifier (self-contained)
            # encode question
            from models.data_utils import tokenize

            tokens = tokenize(question)[:rel_anchor_max_len]
            if not tokens:
                tokens = ["<unk>"]
            stoi = {w: i for i, w in enumerate(rel_anchor_vocab)}
            ids = [stoi.get(t, 1) for t in tokens]
            ids_t = torch.tensor(ids, dtype=torch.long, device=rel_anchor_model.device).unsqueeze(0)
            with torch.no_grad():
                rel_logits, anchor_logits = rel_anchor_model(ids_t)
                rel_idx = int(rel_logits.argmax(dim=1).item())
                anchor_idx = int(anchor_logits.argmax(dim=1).item())
            forced_relation = REL_LABELS[rel_idx]
            forced_anchor = ANCHOR_LABELS[anchor_idx]
        elif relation_model and relation_tokenizer:
            inputs = relation_tokenizer(question, return_tensors="pt", truncation=True, max_length=128).to(
                relation_model.device
            )
            with torch.no_grad():
                logits = relation_model(**inputs).logits
                pred_idx = int(torch.argmax(logits, dim=1).item())
            try:
                from models.mcq_relation_classifier import LABELS
                forced_relation = LABELS[pred_idx]
            except Exception:
                forced_relation = None
        # Prefer trained MCQ head if provided, else geometry fallback
        if mcq_model is not None and mcq_image_root is not None:
            answer = predict_mcq_resnet(
                item,
                mcq_model,
                image_root=str(mcq_image_root),
                depth_root=str(mcq_depth_root) if mcq_depth_root else None,
                img_size=mcq_img_size,
                device=mcq_model.device if hasattr(mcq_model, "device") else torch.device("cpu"),
                forced_relation=forced_relation,
                forced_anchor=forced_anchor,
            )
        else:
            answer = predict_mcq_geo(
                item,
                depth=current_depth_image,
                forced_relation=forced_relation,
                forced_anchor=forced_anchor,
            )
    elif pred_cat == "count":
        if count_model is not None and count_tokenizer is not None and count_image_root is not None:
            answer = predict_count_resnet(
                item,
                count_model,
                count_tokenizer,
                image_root=str(count_image_root),
                img_size=count_img_size,
                max_buffers=count_max_buffers,
                max_pallets=count_max_pallets,
                device=device,
            )
        else:
            answer = predict_count(item)
    elif pred_cat == "distance":
        if distance_model is not None and distance_image_root is not None:
            answer = predict_distance_resnet(
                item,
                distance_model,
                image_root=str(distance_image_root),
                img_size=distance_img_size,
                device=device,
                small_model=distance_small_model,
                small_threshold=distance_small_threshold,
            )
        else:
            # Baseline: distance between first two regions using centers and optional depth
            rles = item.get("rle", [])
            if len(rles) >= 2:
                c0, _, d0 = mask_stats(rles[0], current_depth_image)
                c1, _, d1 = mask_stats(rles[1], current_depth_image)
                if c0 is None or c1 is None:
                    answer = "0.00"
                else:
                    dx = c0[0] - c1[0]
                    dy = c0[1] - c1[1]
                    dd = 0.0
                    if current_depth_image is not None and math.isfinite(d0) and math.isfinite(d1):
                        dd = (d0 - d1) / 1000.0
                    dist = math.sqrt(dx * dx + dy * dy + dd * dd)
                    answer = f"{dist:.2f}"
            else:
                answer = "0.00"
    else:
        return None

    return {"id": item["id"], "normalized_answer": answer}


def main():
    parser = argparse.ArgumentParser(description="Route questions to task heads.")
    parser.add_argument("--input_json", required=True, help="Path to annotations JSON.")
    parser.add_argument("--classifier", required=True, help="Path to trained classifier .pt file.")
    parser.add_argument("--output_json", required=True, help="Where to save predictions.")
    parser.add_argument("--max_items", type=int, default=None, help="Optional limit for debug runs.")
    parser.add_argument(
        "--depth_folder",
        type=str,
        default=None,
        help="Optional depth folder; if provided, depth images with suffix _depth.png will be loaded for MCQ.",
    )
    parser.add_argument(
        "--mcq_model",
        type=str,
        default=None,
        help="Optional path to trained MCQ ResNet head (.pt). By default, MCQ uses geometry/depth head.",
    )
    parser.add_argument(
        "--mcq_image_root",
        type=str,
        default=None,
        help="Image root for MCQ ResNet inference (e.g., DLCV_Final1/val/images). Required if using --mcq_model.",
    )
    parser.add_argument(
        "--mcq_depth_root",
        type=str,
        default=None,
        help="Depth root for MCQ ResNet inference (optional).",
    )
    parser.add_argument("--mcq_img_size", type=int, default=224, help="Resize size for MCQ ResNet crops.")
    parser.add_argument(
        "--relation_model",
        type=str,
        default=None,
        help="Optional path to trained relation classifier (.pt). If set, will use DistilBERT to predict MCQ relation.",
    )
    parser.add_argument(
        "--relation_model_name",
        type=str,
        default="distilbert-base-uncased",
        help="Base model name for relation classifier tokenizer.",
    )
    parser.add_argument(
        "--rel_anchor_model",
        type=str,
        default=None,
        help="Optional path to lightweight relation+anchor classifier (.pt). Overrides relation_model if provided.",
    )
    parser.add_argument(
        "--bert_anchor_model",
        type=str,
        default=None,
        help="Optional path to DistilBERT-based relation+anchor classifier (.pt) trained on anchor.json.",
    )
    parser.add_argument(
        "--count_model",
        type=str,
        default=None,
        help="Optional path to trained count ResNet+BERT head (.pt).",
    )
    parser.add_argument(
        "--count_image_root",
        type=str,
        default=None,
        help="Images root for count head (e.g., DLCV_Final1/val/images). Required if using --count_model.",
    )
    parser.add_argument("--count_img_size", type=int, default=224, help="Resize size for count head crops.")
    parser.add_argument("--count_max_buffers", type=int, default=6, help="Max buffers to consider per sample.")
    parser.add_argument("--count_max_pallets", type=int, default=12, help="Max pallets to consider per sample.")
    parser.add_argument(
        "--distance_model",
        type=str,
        default=None,
        help="Optional path to trained distance ResNet (.pt). If unset, geometry baseline is used.",
    )
    parser.add_argument(
        "--distance_model_small",
        type=str,
        default=None,
        help="Optional <3m specialist distance ResNet; used when main model predicts below threshold.",
    )
    parser.add_argument(
        "--distance_image_root",
        type=str,
        default=None,
        help="Images root for distance model (e.g., DLCV_Final1/val/images). Required if using --distance_model.",
    )
    parser.add_argument("--distance_img_size", type=int, default=224, help="Resize size for distance model crops.")
    parser.add_argument(
        "--distance_small_threshold",
        type=float,
        default=3.0,
        help="Threshold (meters) to trigger the small-distance model.",
    )
    args = parser.parse_args()

    model, vocab, label_to_idx, _, _ = load_classifier(args.classifier)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mcq_model = None
    if args.mcq_model:
        state = torch.load(args.mcq_model, map_location=device)
        vocab_size = state.get("vocab_size", 4000)
        text_dim = state.get("text_dim", 128)
        use_bert_text = state.get("use_bert_text", False)
        bert_model_name = state.get("bert_model_name", "distilbert-base-uncased")
        bert_max_len = state.get("bert_max_len", 128)
        mcq_model = MCQResnetHead(
            rule_dim=len(RULE_TYPES),
            vocab_size=vocab_size,
            text_dim=text_dim,
            use_bert_text=use_bert_text,
            bert_model_name=bert_model_name,
            bert_max_len=bert_max_len,
        ).to(device)
        mcq_model.load_state_dict(state["state_dict"] if "state_dict" in state else state)
        mcq_model.device = device  # attach for convenience
    preds = []

    count_model = None
    count_tokenizer = None
    count_image_root = Path(args.count_image_root) if args.count_image_root else None
    if args.count_model:
        try:
            count_model = load_count_resnet(args.count_model, device)
            bert_name = count_model.cfg.get("bert_model_name", "distilbert-base-uncased") if hasattr(count_model, "cfg") else "distilbert-base-uncased"
            count_tokenizer = load_distil_tokenizer(bert_name)
        except Exception as exc:
            print(f"Warning: failed to load count model ({exc}), falling back to geometry count head.")
            count_model = None
            count_tokenizer = None
            count_image_root = None
    distance_model = None
    distance_small_model = None
    distance_image_root = Path(args.distance_image_root) if args.distance_image_root else None
    if args.distance_model:
        try:
            distance_model = load_distance_resnet(args.distance_model, device)
        except Exception as exc:
            print(f"Warning: failed to load distance model ({exc}), falling back to geometry baseline.")
            distance_model = None
            distance_image_root = None
    if args.distance_model_small:
        try:
            distance_small_model = load_distance_resnet(args.distance_model_small, device)
        except Exception as exc:
            print(f"Warning: failed to load distance small model ({exc}); cascade disabled.")
            distance_small_model = None

    depth_folder = Path(args.depth_folder) if args.depth_folder else None
    mcq_image_root = Path(args.mcq_image_root) if args.mcq_image_root else None
    mcq_depth_root = Path(args.mcq_depth_root) if args.mcq_depth_root else None
    relation_model = None
    relation_tokenizer = None
    rel_anchor_model = None
    rel_anchor_vocab = None
    rel_anchor_max_len = 64
    bert_anchor_model = None
    bert_anchor_tokenizer = None
    bert_rel_list = None
    bert_anchor_max_len = 128
    if args.rel_anchor_model and RelAnchorModel is not None:
        try:
            state = torch.load(args.rel_anchor_model, map_location=device)
            rel_anchor_vocab = state["vocab"]
            rel_anchor_max_len = state.get("max_len", 64)
            rel_anchor_model = RelAnchorModel(vocab_size=len(rel_anchor_vocab)).to(device)
            rel_anchor_model.load_state_dict(state["state_dict"] if "state_dict" in state else state)
            rel_anchor_model.device = device
        except Exception as exc:
            print(f"Warning: failed to load rel_anchor_model ({exc}), falling back to relation_model/keywords.")
            rel_anchor_model = None
            rel_anchor_vocab = None
    if args.relation_model and rel_anchor_model is None:
        try:
            from transformers import DistilBertForSequenceClassification
            from models.mcq_relation_classifier import LABELS

            state = torch.load(args.relation_model, map_location=device)
            model_name = state.get("model_name", args.relation_model_name)
            relation_tokenizer = load_distil_tokenizer(model_name)
            relation_model = DistilBertForSequenceClassification.from_pretrained(
                model_name,
                num_labels=len(LABELS),
            )
            relation_model.load_state_dict(state["state_dict"] if "state_dict" in state else state)
            relation_model.to(device).eval()
        except Exception as exc:
            print(f"Warning: failed to load relation model ({exc}), falling back to keyword rules.")
            relation_model = None
            relation_tokenizer = None
    if args.bert_anchor_model:
        try:
            from models.mcq_anchor_bert import BertRelAnchor

            state = torch.load(args.bert_anchor_model, map_location=device)
            model_name = state.get("model_name", "distilbert-base-uncased")
            bert_anchor_tokenizer = load_distil_tokenizer(model_name)
            bert_rel_list = [r for r, i in sorted(state["rel2id"].items(), key=lambda x: x[1])]
            bert_anchor_max_len = state.get("max_len", 128)
            bert_anchor_model = BertRelAnchor(
                model_name,
                num_rel=len(bert_rel_list),
                num_anchor=state["anchor_classes"],
            )
            bert_anchor_model.load_state_dict(state["state_dict"] if "state_dict" in state else state)
            bert_anchor_model.to(device).eval()
            bert_anchor_model.device = device
        except Exception as exc:
            print(f"Warning: failed to load bert_anchor_model ({exc}), falling back to other relation sources.")
            bert_anchor_model = None
            bert_anchor_tokenizer = None
            bert_rel_list = None
    global current_depth_image
    current_depth_image = None

    for item in stream_json_array(args.input_json, max_items=args.max_items):
        # Load depth if needed
        current_depth_image = None
        if depth_folder is not None:
            depth_path = depth_folder / item["image"].replace(".png", "_depth.png")
            if depth_path.exists():
                current_depth_image = np.array(Image.open(depth_path))

        routed = route_item(
            item,
            model,
            vocab,
            label_to_idx,
            mcq_model=mcq_model,
            mcq_image_root=mcq_image_root,
            mcq_depth_root=mcq_depth_root,
            mcq_img_size=args.mcq_img_size,
            relation_model=relation_model,
            relation_tokenizer=relation_tokenizer,
            rel_anchor_model=rel_anchor_model,
            rel_anchor_vocab=rel_anchor_vocab,
            rel_anchor_max_len=rel_anchor_max_len,
            bert_anchor_model=bert_anchor_model,
            bert_anchor_tokenizer=bert_anchor_tokenizer,
            bert_rel_list=bert_rel_list,
            bert_anchor_max_len=bert_anchor_max_len,
            count_model=count_model,
            count_tokenizer=count_tokenizer,
            count_image_root=count_image_root,
            count_img_size=args.count_img_size,
            count_max_buffers=args.count_max_buffers,
            count_max_pallets=args.count_max_pallets,
            distance_model=distance_model,
            distance_small_model=distance_small_model,
            distance_image_root=distance_image_root,
            distance_img_size=args.distance_img_size,
            distance_small_threshold=args.distance_small_threshold,
            device=device,
        )
        if routed is not None:
            preds.append(routed)

    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(json.dumps(preds, indent=2))
    print(f"Saved {len(preds)} predictions to {args.output_json}")


if __name__ == "__main__":
    main()
