import argparse
import hashlib
import math
import os
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pycocotools import mask as mask_utils
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm

from .data_utils import stream_json_array, tokenize

# Lazy import transformers for optional BERT text encoder
try:
    from transformers import DistilBertModel, DistilBertTokenizerFast
except Exception:
    DistilBertModel = None
    DistilBertTokenizerFast = None

RULE_TYPES = ["min_dist", "max_dist", "min_x", "max_x", "min_depth", "max_depth", "max_area", "min_area"]
REL2ID = {r: i for i, r in enumerate(RULE_TYPES)}


def parse_keyword(question: str) -> str:
    q = question.lower()
    if any(k in q for k in ["closest", "nearest", "most suitable", "best choice", "best pallet", "optimal"]):
        return "min_dist"
    if any(k in q for k in ["farthest", "furthest"]):
        return "max_dist"
    if "left" in q:
        return "min_x"
    if "right" in q:
        return "max_x"
    if any(k in q for k in ["front", "ahead"]):
        return "min_depth"
    if any(k in q for k in ["behind", "back"]):
        return "max_depth"
    if any(k in q for k in ["largest", "biggest"]):
        return "max_area"
    if any(k in q for k in ["smallest", "fewest"]):
        return "min_area"
    return "min_dist"


def one_hot_rule(rule: str) -> torch.Tensor:
    vec = torch.zeros(len(RULE_TYPES), dtype=torch.float32)
    if rule in RULE_TYPES:
        vec[RULE_TYPES.index(rule)] = 1.0
    return vec


def hash_tokens(question: str, vocab_size: int) -> List[int]:
    """Hash tokens into a fixed vocab space for EmbeddingBag."""
    tokens = tokenize(question)
    ids = []
    for tok in tokens:
        h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
        ids.append(h % vocab_size)
    if not ids:
        ids = [0]
    return ids


def mask_center_area_depth(rle: dict, depth: np.ndarray | None) -> Tuple[Tuple[float, float] | None, float, float]:
    mask = mask_utils.decode(rle)
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None, 0.0, float("inf")
    center = (float(xs.mean()), float(ys.mean()))
    area = float(mask.sum())
    if depth is None:
        mean_depth = float("inf")
    else:
        masked = depth * (mask > 0)
        count = (mask > 0).sum()
        mean_depth = float(masked.sum() / max(count, 1))
    return center, area, mean_depth


def select_anchor(question: str, num_masks: int) -> int:
    """Choose anchor index based on heuristics."""
    q = question.lower()
    if num_masks <= 1:
        return 0
    if num_masks > 2 and (("for the" in q and "<mask>" in q) or any(k in q for k in ["pick up", "pickup", "to pick"])):
        return num_masks - 1
    if num_masks > 2:
        return num_masks - 1
    return 0


class MCQDataset(Dataset):
    def __init__(
        self,
        json_path: str,
        image_root: str,
        depth_root: str | None = None,
        max_items: int | None = None,
        img_size: int = 224,
        vocab_size: int = 4000,
        tokenizer=None,
        bert_max_len: int = 128,
    ):
        self.items: List[Dict] = []
        for item in stream_json_array(json_path, max_items=None):
            if item.get("category") != "mcq":
                continue
            self.items.append(item)
            if max_items is not None and len(self.items) >= max_items:
                break
        self.image_root = Path(image_root)
        self.depth_root = Path(depth_root) if depth_root else None
        self.vocab_size = vocab_size
        self.tokenizer = tokenizer
        self.bert_max_len = bert_max_len
        self.transform = transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int):
        item = self.items[idx]
        img_path = self.image_root / item["image"]
        try:
            image = Image.open(img_path).convert("RGB")
        except (OSError, FileNotFoundError):
            # Corrupted or missing image; return empty sample to be skipped in collate
            return {"candidates": [], "rule_vec": torch.zeros(len(RULE_TYPES)), "text_ids": torch.tensor([], dtype=torch.long), "label": 0, "skip": True}
        W, H = image.size

        depth = None
        if self.depth_root:
            depth_path = self.depth_root / item["image"].replace(".png", "_depth.png")
            if depth_path.exists():
                try:
                    depth = np.array(Image.open(depth_path))
                except (OSError, FileNotFoundError):
                    depth = None

        question = ""
        for turn in item.get("conversations", []):
            if turn.get("from") == "human":
                question = turn.get("value", "")
                break
        rule = parse_keyword(question)
        rule_vec = one_hot_rule(rule)
        text_ids = hash_tokens(question, self.vocab_size)
        bert_ids = None
        bert_mask = None
        if self.tokenizer is not None:
            enc = self.tokenizer(
                question,
                truncation=True,
                padding="max_length",
                max_length=self.bert_max_len,
                return_tensors="pt",
            )
            bert_ids = enc["input_ids"].squeeze(0)
            bert_mask = enc["attention_mask"].squeeze(0)

        anchor_idx = select_anchor(question, len(item["rle"]))
        anchor_center, anchor_area, anchor_depth = mask_center_area_depth(item["rle"][anchor_idx], depth)

        candidates = []
        for i, rle in enumerate(item["rle"]):
            try:
                center, area, mean_depth = mask_center_area_depth(rle, depth)
                if center is None:
                    continue

                mask = mask_utils.decode(rle)
                if mask.ndim == 3:
                    mask = mask[:, :, 0]
                # Some masks are transposed (shape W x H); align to image H x W.
                if mask.shape != (H, W):
                    if mask.shape == (W, H):
                        mask = mask.T
                    else:
                        # skip malformed mask
                        continue
                # after correction, if still mismatched, clamp/pad to image bounds to avoid OOB
                if mask.shape != (H, W):
                    mask = mask[:H, :W]
                    # pad if smaller
                    if mask.shape != (H, W):
                        padded = np.zeros((H, W), dtype=mask.dtype)
                        h0, w0 = mask.shape
                        padded[:h0, :w0] = mask
                        mask = padded
                ys, xs = np.nonzero(mask)
                if ys.size == 0 or xs.size == 0:
                    continue
                x0, x1 = xs.min(), xs.max()
                y0, y1 = ys.min(), ys.max()
                padx = max(1, int((x1 - x0) * 0.1))
                pady = max(1, int((y1 - y0) * 0.1))
                x0 = max(0, x0 - padx)
                x1 = min(W - 1, x1 + padx)
                y0 = max(0, y0 - pady)
                y1 = min(H - 1, y1 + pady)

                arr = np.array(image)
                # safer mask application to avoid OOB boolean indexing
                mask_float = mask.astype(np.float32)
                if mask_float.shape != arr.shape[:2]:
                    mask_float = mask_float[: arr.shape[0], : arr.shape[1]]
                arr = (arr * mask_float[..., None]).astype(np.uint8)
                cropped = Image.fromarray(arr[y0 : y1 + 1, x0 : x1 + 1])
                tensor = self.transform(cropped)

                if anchor_center is None:
                    dx = dy = dist = depth_diff = 0.0
                    area_ratio = 1.0
                    anchor_cx = anchor_cy = 0.0
                else:
                    dx = (center[0] - anchor_center[0]) / W
                    dy = (center[1] - anchor_center[1]) / H
                    dist = math.dist(center, anchor_center) / math.sqrt(W * W + H * H)
                    depth_diff = 0.0
                    if math.isfinite(mean_depth) and math.isfinite(anchor_depth):
                        depth_diff = (mean_depth - anchor_depth) / 1000.0
                    area_ratio = area / max(anchor_area, 1e-6)
                    anchor_cx = anchor_center[0] / W
                    anchor_cy = anchor_center[1] / H

                cx_norm = center[0] / W
                cy_norm = center[1] / H
                area_norm = area / float(W * H)
                is_anchor = 1.0 if i == anchor_idx else 0.0

                geom = torch.tensor(
                    [dx, dy, dist, depth_diff, area_ratio, cx_norm, cy_norm, area_norm, is_anchor],
                    dtype=torch.float32,
                )
                candidates.append({"image": tensor, "geom": geom})
            except Exception:
                continue

        label = int(item["normalized_answer"])
        if label >= len(candidates):
            label = max(0, len(candidates) - 1)

        if not candidates:
            return {"candidates": [], "rule_vec": rule_vec, "text_ids": torch.tensor([], dtype=torch.long), "label": 0, "skip": True}

        return {
            "candidates": candidates,
            "rule_vec": rule_vec,
            "text_ids": torch.tensor(text_ids, dtype=torch.long),
            "bert_ids": bert_ids,
            "bert_mask": bert_mask,
            "label": label,
        }


def mcq_collate(batch: List[Dict]) -> Dict:
    images = []
    geoms = []
    rules = []
    text_ids = []
    text_offsets = []
    bert_ids = []
    bert_masks = []
    slices = []
    offset = 0
    for sample in batch:
        if sample.get("skip"):
            continue
        n = len(sample["candidates"])
        if n == 0:
            continue
        for _ in range(n):
            text_offsets.append(len(text_ids))
            text_ids.extend(sample["text_ids"].tolist())
        images.extend([c["image"] for c in sample["candidates"]])
        geoms.extend([c["geom"] for c in sample["candidates"]])
        rules.extend([sample["rule_vec"] for _ in range(n)])
        if sample.get("bert_ids") is not None:
            bert_ids.append(sample["bert_ids"])
            bert_masks.append(sample["bert_mask"])
        slices.append((offset, offset + n, sample["label"]))
        offset += n
    bert_input_ids = torch.stack(bert_ids) if bert_ids else torch.empty(0, dtype=torch.long)
    bert_attention = torch.stack(bert_masks) if bert_masks else torch.empty(0, dtype=torch.long)
    return {
        "images": torch.stack(images) if images else torch.empty(0),
        "geoms": torch.stack(geoms) if geoms else torch.empty(0),
        "rules": torch.stack(rules) if rules else torch.empty(0),
        "text_ids": torch.tensor(text_ids, dtype=torch.long) if text_ids else torch.empty(0, dtype=torch.long),
        "text_offsets": torch.tensor(text_offsets, dtype=torch.long) if text_offsets else torch.empty(0, dtype=torch.long),
        "bert_input_ids": bert_input_ids,
        "bert_attention_mask": bert_attention,
        "slices": slices,
    }


def build_transform(img_size: int):
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


class MCQResnetHead(nn.Module):
    def __init__(
        self,
        rule_dim: int,
        vocab_size: int = 4000,
        text_dim: int = 128,
        geom_dim: int = 9,
        embed_dim: int = 256,
        use_bert_text: bool = False,
        bert_model_name: str = "distilbert-base-uncased",
        freeze_bert: bool = False,
        bert_max_len: int = 128,
    ):
        super().__init__()
        base = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        in_dim = base.fc.in_features
        base.fc = nn.Identity()
        self.backbone = base
        self.use_bert_text = use_bert_text
        self.bert_model_name = bert_model_name
        self.bert_max_len = bert_max_len
        if use_bert_text:
            if DistilBertModel is None:
                raise ImportError("transformers is required for BERT text encoding.")
            self.bert = DistilBertModel.from_pretrained(bert_model_name)
            if freeze_bert:
                for p in self.bert.parameters():
                    p.requires_grad = False
            hidden = self.bert.config.hidden_size
            self.text_proj = nn.Linear(hidden, text_dim)
        else:
            self.text_emb = nn.EmbeddingBag(vocab_size, text_dim, mode="mean")
        self.mlp = nn.Sequential(
            nn.Linear(in_dim + geom_dim + rule_dim + text_dim, embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, 1),
        )
        self.vocab_size = vocab_size
        self.text_dim = text_dim

    def forward(
        self,
        images: torch.Tensor,
        geoms: torch.Tensor,
        rules: torch.Tensor,
        text_ids: torch.Tensor,
        offsets: torch.Tensor,
        slices: Optional[List[Tuple[int, int, int]]] = None,
        bert_input_ids: Optional[torch.Tensor] = None,
        bert_attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        feats = self.backbone(images)
        if self.use_bert_text:
            assert bert_input_ids is not None and bert_attention_mask is not None
            bert_out = self.bert(input_ids=bert_input_ids, attention_mask=bert_attention_mask)
            cls = bert_out.last_hidden_state[:, 0]
            cls = self.text_proj(cls)
            if slices is None:
                # assume single question
                text_feat = cls.repeat(feats.size(0), 1)
            else:
                reps = []
                for q_idx, (start, end, _) in enumerate(slices):
                    reps.append(cls[q_idx : q_idx + 1].repeat(end - start, 1))
                text_feat = torch.cat(reps, dim=0)
        else:
            text_feat = self.text_emb(text_ids, offsets)
        merged = torch.cat([feats, geoms, rules, text_feat], dim=1)
        scores = self.mlp(merged).squeeze(-1)
        return scores


def evaluate(model, loader, device):
    model.eval()
    total = 0
    correct = 0
    with torch.no_grad():
        for batch in tqdm(loader, desc="val", leave=False):
            if batch["images"].numel() == 0:
                continue
            images = batch["images"].to(device)
            geoms = batch["geoms"].to(device)
            rules = batch["rules"].to(device)
            text_ids = batch["text_ids"].to(device)
            text_offsets = batch["text_offsets"].to(device)
            bert_ids = batch["bert_input_ids"].to(device) if batch["bert_input_ids"].numel() > 0 else None
            bert_mask = batch["bert_attention_mask"].to(device) if batch["bert_attention_mask"].numel() > 0 else None
            logits = model(
                images,
                geoms,
                rules,
                text_ids,
                text_offsets,
                slices=batch["slices"],
                bert_input_ids=bert_ids,
                bert_attention_mask=bert_mask,
            )
            for start, end, label in batch["slices"]:
                slice_logits = logits[start:end]
                if slice_logits.numel() == 0:
                    continue
                pred = int(torch.argmax(slice_logits).item())
                total += 1
                if pred == label:
                    correct += 1
    return correct / max(total, 1)


def train_one_epoch(model, loader, optim, device):
    model.train()
    total_loss = 0.0
    total_samples = 0
    for batch in tqdm(loader, desc="train", leave=False):
        if batch["images"].numel() == 0:
            continue
        images = batch["images"].to(device)
        geoms = batch["geoms"].to(device)
        rules = batch["rules"].to(device)
        text_ids = batch["text_ids"].to(device)
        text_offsets = batch["text_offsets"].to(device)
        bert_ids = batch["bert_input_ids"].to(device) if batch["bert_input_ids"].numel() > 0 else None
        bert_mask = batch["bert_attention_mask"].to(device) if batch["bert_attention_mask"].numel() > 0 else None
        logits = model(
            images,
            geoms,
            rules,
            text_ids,
            text_offsets,
            slices=batch["slices"],
            bert_input_ids=bert_ids,
            bert_attention_mask=bert_mask,
        )
        loss = 0.0
        count = 0
        for start, end, label in batch["slices"]:
            slice_logits = logits[start:end]
            if slice_logits.numel() == 0:
                continue
            loss += F.cross_entropy(slice_logits.view(1, -1), torch.tensor([label], device=device))
            count += 1
        if count == 0:
            continue
        loss = loss / count
        optim.zero_grad()
        loss.backward()
        optim.step()
        total_loss += loss.item() * count
        total_samples += count
    return total_loss / max(total_samples, 1)


def prepare_mcq_inputs(
    item: Dict,
    image_root: str,
    depth_root: str | None,
    img_size: int,
    device: torch.device,
    model: MCQResnetHead,
    tokenizer=None,
    bert_max_len: int = 128,
):
    img_path = Path(image_root) / item["image"]
    if not img_path.exists():
        return None
    image = Image.open(img_path).convert("RGB")
    W, H = image.size
    depth = None
    if depth_root:
        depth_path = Path(depth_root) / item["image"].replace(".png", "_depth.png")
        if depth_path.exists():
            depth = np.array(Image.open(depth_path))

    question = ""
    for turn in item.get("conversations", []):
        if turn.get("from") == "human":
            question = turn.get("value", "")
            break
    rule_vec = one_hot_rule(parse_keyword(question))
    text_ids = hash_tokens(question, model.vocab_size)
    bert_ids = None
    bert_mask = None
    if model.use_bert_text and tokenizer is not None:
        enc = tokenizer(
            question,
            truncation=True,
            padding="max_length",
            max_length=bert_max_len,
            return_tensors="pt",
        )
        bert_ids = enc["input_ids"].squeeze(0)
        bert_mask = enc["attention_mask"].squeeze(0)

    anchor_idx = select_anchor(question, len(item["rle"]))
    anchor_center, anchor_area, anchor_depth = mask_center_area_depth(item["rle"][anchor_idx], depth)

    transform = build_transform(img_size)
    images = []
    geoms = []
    rules = []
    idx_map = []
    for i, rle in enumerate(item["rle"]):
        center, area, mean_depth = mask_center_area_depth(rle, depth)
        if center is None:
            continue
        mask = mask_utils.decode(rle)
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        ys, xs = np.nonzero(mask)
        x0, x1 = xs.min(), xs.max()
        y0, y1 = ys.min(), ys.max()
        padx = max(1, int((x1 - x0) * 0.1))
        pady = max(1, int((y1 - y0) * 0.1))
        x0 = max(0, x0 - padx)
        x1 = min(W - 1, x1 + padx)
        y0 = max(0, y0 - pady)
        y1 = min(H - 1, y1 + pady)

        arr = np.array(image)
        arr[mask == 0] = 0
        cropped = Image.fromarray(arr[y0 : y1 + 1, x0 : x1 + 1])
        tensor = transform(cropped)

        if anchor_center is None:
            dx = dy = dist = depth_diff = 0.0
            area_ratio = 1.0
        else:
            dx = (center[0] - anchor_center[0]) / W
            dy = (center[1] - anchor_center[1]) / H
            dist = math.dist(center, anchor_center) / math.sqrt(W * W + H * H)
            depth_diff = 0.0
            if math.isfinite(mean_depth) and math.isfinite(anchor_depth):
                depth_diff = (mean_depth - anchor_depth) / 1000.0
            area_ratio = area / max(anchor_area, 1e-6)

        cx_norm = center[0] / W
        cy_norm = center[1] / H
        area_norm = area / float(W * H)
        is_anchor = 1.0 if i == anchor_idx else 0.0
        geom = torch.tensor(
            [dx, dy, dist, depth_diff, area_ratio, cx_norm, cy_norm, area_norm, is_anchor],
            dtype=torch.float32,
        )
        images.append(tensor)
        geoms.append(geom)
        rules.append(rule_vec)
        idx_map.append(i)

    if not images:
        return None

    # replicate text per candidate
    offsets = []
    text_concat = []
    for _ in range(len(images)):
        offsets.append(len(text_concat))
        text_concat.extend(text_ids)
    images = torch.stack(images).to(device)
    geoms = torch.stack(geoms).to(device)
    rules = torch.stack(rules).to(device)
    text_tensor = torch.tensor(text_concat, dtype=torch.long, device=device)
    offset_tensor = torch.tensor(offsets, dtype=torch.long, device=device)
    bert_ids_t = bert_ids.to(device) if bert_ids is not None else None
    bert_mask_t = bert_mask.to(device) if bert_mask is not None else None
    return images, geoms, rules, text_tensor, offset_tensor, idx_map, bert_ids_t, bert_mask_t


def predict_mcq_resnet(
    item: Dict,
    model: MCQResnetHead,
    image_root: str,
    depth_root: str | None,
    img_size: int,
    device: torch.device,
    forced_relation: str | None = None,
    forced_anchor: int | None = None,
) -> str:
    model.eval()
    # use BERT tokenizer if model expects BERT text
    bert_tok = None
    if getattr(model, "use_bert_text", False) and DistilBertTokenizerFast is not None:
        bert_tok = DistilBertTokenizerFast.from_pretrained(getattr(model, "bert_model_name", "distilbert-base-uncased"))
    prepared = prepare_mcq_inputs(item, image_root, depth_root, img_size, device, model, tokenizer=bert_tok, bert_max_len=getattr(model, "bert_max_len", 128) if hasattr(model, "bert_max_len") else 128)
    if prepared is None:
        return "0"
    images, geoms, rules, text_ids, offsets, idx_map, bert_ids, bert_mask = prepared

    # override relation/anchor rule features if forced
    if forced_relation is not None:
        rel_id = REL2ID.get(forced_relation, REL2ID["min_dist"])
        rules[:, : len(RULE_TYPES)] = 0
        rules[:, rel_id] = 1
    if forced_anchor is not None and 0 <= forced_anchor < geoms.shape[0]:
        # Override is_anchor flag in geom features (last element)
        geoms[:, -1] = 0.0
        geoms[forced_anchor, -1] = 1.0

    bert_ids_in = bert_ids.unsqueeze(0) if bert_ids is not None else None
    bert_mask_in = bert_mask.unsqueeze(0) if bert_mask is not None else None
    slices = [(0, len(idx_map), 0)]
    with torch.no_grad():
        scores = model(
            images,
            geoms,
            rules,
            text_ids,
            offsets,
            slices=slices,
            bert_input_ids=bert_ids_in,
            bert_attention_mask=bert_mask_in,
        )
        pred_local = int(torch.argmax(scores).item())
    pred_idx = idx_map[pred_local]
    return str(pred_idx)


def main():
    parser = argparse.ArgumentParser(description="Train MCQ head with ResNet features and text embedding.")
    parser.add_argument("--train_json", default="DLCV_Final1/train.json")
    parser.add_argument("--val_json", default="DLCV_Final1/val.json")
    parser.add_argument("--image_root", default="DLCV_Final1/train/images")
    parser.add_argument("--depth_root", default=None)
    parser.add_argument("--val_image_root", default="DLCV_Final1/val/images")
    parser.add_argument("--val_depth_root", default=None)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4, help="Number of questions per batch (variable candidates).")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--max_train", type=int, default=None, help="Limit training MCQ samples for quick run.")
    parser.add_argument("--max_val", type=int, default=None, help="Limit val MCQ samples for quick run.")
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--text_vocab_size", type=int, default=4000)
    parser.add_argument("--text_dim", type=int, default=128)
    parser.add_argument("--use_bert_text", action="store_true", help="Use DistilBERT CLS as text embedding instead of hash BOW.")
    parser.add_argument("--bert_model_name", type=str, default="distilbert-base-uncased")
    parser.add_argument("--bert_max_len", type=int, default=128)
    parser.add_argument("--freeze_bert", action="store_true", help="Freeze BERT weights during training.")
    parser.add_argument("--save_path", default="models/mcq_resnet.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bert_tokenizer = None
    if args.use_bert_text:
        if DistilBertTokenizerFast is None:
            raise ImportError("transformers is required for --use_bert_text")
        bert_tokenizer = DistilBertTokenizerFast.from_pretrained(args.bert_model_name)
    train_ds = MCQDataset(
        args.train_json,
        image_root=args.image_root,
        depth_root=args.depth_root,
        max_items=args.max_train,
        img_size=args.img_size,
        vocab_size=args.text_vocab_size,
        tokenizer=bert_tokenizer if args.use_bert_text else None,
        bert_max_len=args.bert_max_len,
    )
    val_ds = MCQDataset(
        args.val_json,
        image_root=args.val_image_root,
        depth_root=args.val_depth_root,
        max_items=args.max_val,
        img_size=args.img_size,
        vocab_size=args.text_vocab_size,
        tokenizer=bert_tokenizer if args.use_bert_text else None,
        bert_max_len=args.bert_max_len,
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=mcq_collate, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=mcq_collate, num_workers=2)

    model = MCQResnetHead(
        rule_dim=len(RULE_TYPES),
        vocab_size=args.text_vocab_size,
        text_dim=args.text_dim,
        use_bert_text=args.use_bert_text,
        bert_model_name=args.bert_model_name,
        bert_max_len=args.bert_max_len,
        freeze_bert=args.freeze_bert,
    ).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    for epoch in range(args.epochs):
        train_loss = train_one_epoch(model, train_loader, optim, device)
        val_acc = evaluate(model, val_loader, device)
        print(f"Epoch {epoch+1}/{args.epochs} loss={train_loss:.4f} val_acc={val_acc:.3f}")
        ckpt_path = Path(args.save_path).with_suffix(f".epoch{epoch+1}.pt")
        torch.save(
            {
                "state_dict": model.state_dict(),
                "vocab_size": model.vocab_size,
                "text_dim": model.text_dim,
                "img_size": args.img_size,
                "use_bert_text": args.use_bert_text,
                "bert_model_name": args.bert_model_name,
                "bert_max_len": args.bert_max_len,
                "epoch": epoch + 1,
            },
            ckpt_path,
        )
        print(f"Saved checkpoint to {ckpt_path}")

    torch.save(
        {
            "state_dict": model.state_dict(),
            "vocab_size": model.vocab_size,
            "text_dim": model.text_dim,
            "img_size": args.img_size,
            "use_bert_text": args.use_bert_text,
            "bert_model_name": args.bert_model_name,
            "bert_max_len": args.bert_max_len,
        },
        args.save_path,
    )
    print(f"Saved MCQ ResNet head to {args.save_path}")


if __name__ == "__main__":
    main()
