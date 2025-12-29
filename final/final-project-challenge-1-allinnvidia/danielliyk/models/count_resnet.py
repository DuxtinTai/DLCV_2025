"""
Count head with BERT text encoder + ResNet image encoder.

Training goal:
- Text (BERT) learns which buffer is referenced (left/right/closest...).
- ResNet encodes buffer/pallet crops.
- Pair head learns whether a pallet is inside the chosen buffer (self-labeled by geometry overlap).
- Count head outputs 0–4 classes from aggregated pair probabilities.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm

from .count_head import (
    BUFFER_COVER_RATIO,
    PALLET_OVERLAP_RATIO,
    mask_center_area,
    split_mask_roles,
)
from .data_utils import stream_json_array

try:
    from transformers import DistilBertModel, DistilBertTokenizerFast
except Exception as exc:  # pragma: no cover - optional dependency
    DistilBertModel = None
    DistilBertTokenizerFast = None
    _BERT_IMPORT_ERROR = exc
else:
    _BERT_IMPORT_ERROR = None


def build_transform(img_size: int):
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def masked_crop(image: Image.Image, mask: np.ndarray, pad_ratio: float = 0.1) -> Image.Image | None:
    """Crop the image to the mask bbox with padding; returns None if mask empty."""
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    W, H = image.size
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    padx = max(1, int((x1 - x0) * pad_ratio))
    pady = max(1, int((y1 - y0) * pad_ratio))
    x0 = max(0, x0 - padx)
    x1 = min(W - 1, x1 + padx)
    y0 = max(0, y0 - pady)
    y1 = min(H - 1, y1 + pady)
    arr = np.array(image)
    arr[mask == 0] = 0
    return Image.fromarray(arr[y0 : y1 + 1, x0 : x1 + 1])


def iou_from_masks(a: np.ndarray, b: np.ndarray) -> float:
    inter = float(np.logical_and(a > 0, b > 0).sum())
    if inter == 0:
        return 0.0
    union = float((a > 0).sum() + (b > 0).sum() - inter)
    return inter / max(union, 1.0)


@dataclass
class Sample:
    buffer_imgs: torch.Tensor  # (Bbuf, 3, H, W)
    pallet_imgs: torch.Tensor  # (Bpal, 3, H, W)
    buffer_geom: torch.Tensor  # (Bbuf, 3)
    pallet_geom: torch.Tensor  # (Bpal, 3)
    pair_geom: torch.Tensor  # (Bpal, 4) relative to target buffer
    buffer_mask: torch.Tensor  # (Bbuf,) bool
    pallet_mask: torch.Tensor  # (Bpal,) bool
    buffer_label: int
    count_label: int
    inside_labels: torch.Tensor  # (Bpal,) int {-1,0,1}; -1 means ignore
    input_ids: torch.Tensor
    attention_mask: torch.Tensor


class CountDataset(Dataset):
    """Dataset for count head training with BERT + ResNet."""

    def __init__(
        self,
        json_path: str,
        image_root: str,
        max_items: Optional[int] = None,
        img_size: int = 224,
        max_buffers: int = 6,
        max_pallets: int = 12,
        bert_model_name: str = "distilbert-base-uncased",
    ):
        if DistilBertTokenizerFast is None:
            raise ImportError(
                "transformers is required for CountDataset; install it or use the geometry-only head."
            ) from _BERT_IMPORT_ERROR
        self.items = [item for item in stream_json_array(json_path, max_items=max_items) if item.get("category") == "count"]
        self.image_root = Path(image_root)
        self.img_size = img_size
        self.transform = build_transform(img_size)
        self.max_buffers = max_buffers
        self.max_pallets = max_pallets
        self.tokenizer = DistilBertTokenizerFast.from_pretrained(bert_model_name)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int) -> Optional[Sample]:
        item = self.items[idx]
        image_path = self.image_root / item["image"]
        try:
            image = Image.open(image_path).convert("RGB")
        except (OSError, FileNotFoundError):
            return None
        W, H = image.size
        gt_count = int(item.get("normalized_answer", 0))
        question = ""
        for turn in item.get("conversations", []):
            if turn.get("from") == "human":
                question = turn.get("value", "")
                break

        rles = item.get("rle", [])
        buffer_idxs, pallet_idxs, shelf_idxs = split_mask_roles(question, len(rles))

        centers: List[Tuple[float, float] | None] = []
        areas: List[float] = []
        masks: List[np.ndarray] = []
        for rle in rles:
            c, a, m = mask_center_area(rle)
            centers.append(c)
            areas.append(a)
            masks.append(m)

        # Filter usable buffers/pallets and keep original indices for labeling.
        buffer_map: List[Tuple[int, np.ndarray, float, Tuple[float, float] | None]] = []
        for idx_buf in buffer_idxs:
            if idx_buf < len(masks) and centers[idx_buf] is not None:
                buffer_map.append((idx_buf, masks[idx_buf], areas[idx_buf], centers[idx_buf]))
        pallet_map: List[Tuple[int, np.ndarray, float]] = []
        for idx_pal in pallet_idxs:
            if idx_pal < len(masks):
                pallet_map.append((idx_pal, masks[idx_pal], areas[idx_pal]))

        if not buffer_map or not pallet_map:
            return None

        # Self-label: choose buffer whose overlapping pallet count matches GT.
        target_buffer_local = None
        inside_labels_full: Dict[int, List[int]] = {}
        for local_b, (_, buf_mask, buf_area, _) in enumerate(buffer_map):
            inside_list = []
            count_inside = 0
            for _, pal_mask, pal_area in pallet_map:
                pal_area = max(pal_area, 1.0)
                inter = float(np.logical_and(buf_mask > 0, pal_mask > 0).sum())
                inside = (inter / pal_area) >= PALLET_OVERLAP_RATIO or (inter / max(buf_area, 1.0)) >= BUFFER_COVER_RATIO
                inside_list.append(int(inside))
                if inside:
                    count_inside += 1
            inside_labels_full[local_b] = inside_list
            if count_inside == gt_count and target_buffer_local is None:
                target_buffer_local = local_b

        if target_buffer_local is None:
            return None
        if target_buffer_local >= self.max_buffers:
            return None

        # Build crops and features (truncate to max_buffers/max_pallets).
        buffer_tensors: List[torch.Tensor] = []
        buffer_geom: List[List[float]] = []
        buffer_valid = 0
        for local_b, (_, buf_mask, buf_area, center) in enumerate(buffer_map[: self.max_buffers]):
            crop = masked_crop(image, buf_mask)
            if crop is None:
                buffer_tensors.append(torch.zeros(3, self.img_size, self.img_size))
                buffer_geom.append([0.0, 0.0, 0.0])
                continue
            tensor = self.transform(crop)
            buffer_tensors.append(tensor)
            cx, cy = center if center is not None else (0.0, 0.0)
            buffer_geom.append([cx / max(W, 1), cy / max(H, 1), buf_area / max(W * H, 1)])
            buffer_valid += 1

        pallet_tensors: List[torch.Tensor] = []
        pallet_geom: List[List[float]] = []
        inside_labels: List[int] = []
        pair_geom: List[List[float]] = []
        buf_mask = buffer_map[target_buffer_local][1]
        buf_center = buffer_map[target_buffer_local][3]
        buf_area = max(buffer_map[target_buffer_local][2], 1.0)
        bx, by = buf_center if buf_center is not None else (0.0, 0.0)
        for local_p, (_, pal_mask, pal_area) in enumerate(pallet_map[: self.max_pallets]):
            crop = masked_crop(image, pal_mask)
            if crop is None:
                pallet_tensors.append(torch.zeros(3, self.img_size, self.img_size))
                pallet_geom.append([0.0, 0.0, 0.0])
                inside_labels.append(-1)
                pair_geom.append([0.0, 0.0, 0.0, 0.0])
                continue
            tensor = self.transform(crop)
            pallet_tensors.append(tensor)
            ys, xs = np.nonzero(pal_mask)
            if xs.size == 0:
                cx, cy = 0.0, 0.0
            else:
                cx, cy = float(xs.mean()), float(ys.mean())
            area_norm = pal_area / max(W * H, 1)
            pallet_geom.append([cx / max(W, 1), cy / max(H, 1), area_norm])
            inter = float(np.logical_and(buf_mask > 0, pal_mask > 0).sum())
            pal_area = max(pal_area, 1.0)
            inside = (inter / pal_area) >= PALLET_OVERLAP_RATIO or (inter / buf_area) >= BUFFER_COVER_RATIO
            inside_labels.append(int(inside))
            iou = iou_from_masks(buf_mask, pal_mask)
            dx = (cx - bx) / max(W, 1)
            dy = (cy - by) / max(H, 1)
            pair_geom.append([dx, dy, pal_area / buf_area, iou])

        # Padding to fixed sizes
        def pad_list(tensors: List[torch.Tensor], max_len: int):
            if not tensors:
                return torch.zeros((max_len, 3, self.img_size, self.img_size))
            c, h, w = tensors[0].shape
            out = torch.zeros((max_len, c, h, w))
            for i in range(min(len(tensors), max_len)):
                out[i] = tensors[i]
            return out

        buffer_tensor = pad_list(buffer_tensors, self.max_buffers)
        pallet_tensor = pad_list(pallet_tensors, self.max_pallets)

        def pad_feats(feats: List[List[float]], max_len: int):
            out = torch.zeros((max_len, len(feats[0]) if feats else 1))
            for i in range(min(len(feats), max_len)):
                out[i] = torch.tensor(feats[i], dtype=torch.float32)
            return out

        buffer_geom_t = pad_feats(buffer_geom, self.max_buffers)
        pallet_geom_t = pad_feats(pallet_geom, self.max_pallets)
        pair_geom_t = pad_feats(pair_geom, self.max_pallets)

        buffer_mask = torch.zeros(self.max_buffers, dtype=torch.bool)
        buffer_mask[: min(len(buffer_map), self.max_buffers)] = True
        pallet_mask = torch.zeros(self.max_pallets, dtype=torch.bool)
        pallet_mask[: min(len(pallet_map), self.max_pallets)] = True

        inside_labels_t = torch.full((self.max_pallets,), -1, dtype=torch.long)
        for i in range(min(len(inside_labels), self.max_pallets)):
            inside_labels_t[i] = inside_labels[i]

        enc = self.tokenizer(
            question,
            truncation=True,
            padding="max_length",
            max_length=128,
            return_tensors="pt",
        )
        return Sample(
            buffer_imgs=buffer_tensor,
            pallet_imgs=pallet_tensor,
            buffer_geom=buffer_geom_t,
            pallet_geom=pallet_geom_t,
            pair_geom=pair_geom_t,
            buffer_mask=buffer_mask,
            pallet_mask=pallet_mask,
            buffer_label=target_buffer_local,
            count_label=min(gt_count, 4),
            inside_labels=inside_labels_t,
            input_ids=enc["input_ids"].squeeze(0),
            attention_mask=enc["attention_mask"].squeeze(0),
        )


def count_collate(batch: List[Optional[Sample]]):
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    def stack(field: str):
        return torch.stack([getattr(b, field) for b in batch], dim=0)
    return {
        "buffer_imgs": stack("buffer_imgs"),
        "pallet_imgs": stack("pallet_imgs"),
        "buffer_geom": stack("buffer_geom"),
        "pallet_geom": stack("pallet_geom"),
        "pair_geom": stack("pair_geom"),
        "buffer_mask": stack("buffer_mask"),
        "pallet_mask": stack("pallet_mask"),
        "buffer_label": torch.tensor([b.buffer_label for b in batch], dtype=torch.long),
        "count_label": torch.tensor([b.count_label for b in batch], dtype=torch.long),
        "inside_labels": stack("inside_labels"),
        "input_ids": stack("input_ids"),
        "attention_mask": stack("attention_mask"),
    }


class CountResnetModel(nn.Module):
    def __init__(
        self,
        max_buffers: int = 6,
        max_pallets: int = 12,
        num_count_classes: int = 5,
        bert_model_name: str = "distilbert-base-uncased",
        text_dim: int = 256,
        geom_dim: int = 4,
        hidden_dim: int = 256,
        freeze_backbone: bool = False,
        freeze_bert: bool = False,
    ):
        super().__init__()
        if DistilBertModel is None:
            raise ImportError("transformers is required for CountResnetModel.") from _BERT_IMPORT_ERROR
        self.max_buffers = max_buffers
        self.max_pallets = max_pallets
        self.text_encoder = DistilBertModel.from_pretrained(bert_model_name)
        if freeze_bert:
            for p in self.text_encoder.parameters():
                p.requires_grad = False
        self.text_proj = nn.Linear(self.text_encoder.config.hidden_size, text_dim)

        base = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        in_dim = base.fc.in_features
        base.fc = nn.Identity()
        self.backbone = base
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        self.buffer_head = nn.Sequential(
            nn.Linear(in_dim + text_dim + 3, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )
        self.pair_head = nn.Sequential(
            nn.Linear(in_dim * 2 + text_dim + geom_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )
        self.count_head = nn.Sequential(
            nn.Linear(in_dim + text_dim + in_dim + 3, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_count_classes),
        )

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        use_pred_buffer: bool = False,
    ):
        buffer_imgs = batch["buffer_imgs"]
        pallet_imgs = batch["pallet_imgs"]
        buffer_geom = batch["buffer_geom"]
        pallet_geom = batch["pallet_geom"]
        pair_geom = batch["pair_geom"]
        buffer_mask = batch["buffer_mask"]
        pallet_mask = batch["pallet_mask"]
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]

        B, Bbuf, _, H, W = buffer_imgs.shape
        _, Bpal, _, _, _ = pallet_imgs.shape

        flat_buffers = buffer_imgs.view(B * Bbuf, 3, H, W)
        flat_pallets = pallet_imgs.view(B * Bpal, 3, H, W)

        buf_feats = self.backbone(flat_buffers).view(B, Bbuf, -1)
        pal_feats = self.backbone(flat_pallets).view(B, Bpal, -1)

        txt = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        txt = self.text_proj(txt)  # (B, text_dim)

        # Buffer logits
        txt_buf = txt.unsqueeze(1).expand(-1, Bbuf, -1)
        buf_in = torch.cat([buf_feats, txt_buf, buffer_geom], dim=-1)
        buf_logits = self.buffer_head(buf_in).squeeze(-1)  # (B, Bbuf)
        buf_logits = buf_logits.masked_fill(~buffer_mask, float("-inf"))
        buffer_probs = F.softmax(buf_logits, dim=1)

        # Choose buffer
        if use_pred_buffer:
            chosen_idx = buffer_probs.argmax(dim=1)  # (B,)
        else:
            chosen_idx = batch.get("buffer_label")
        if chosen_idx is None:
            chosen_idx = buffer_probs.argmax(dim=1)
        target_buf_feat = torch.gather(
            buf_feats,
            dim=1,
            index=chosen_idx.view(B, 1, 1).expand(-1, 1, buf_feats.size(-1)),
        ).squeeze(1)  # (B, feat)
        target_buf_geom = torch.gather(
            buffer_geom,
            dim=1,
            index=chosen_idx.view(B, 1, 1).expand(-1, 1, buffer_geom.size(-1)),
        ).squeeze(1)

        # Pair logits (pallets vs chosen buffer)
        txt_pal = txt.unsqueeze(1).expand(-1, Bpal, -1)
        buf_feat_exp = target_buf_feat.unsqueeze(1).expand(-1, Bpal, -1)
        pair_in = torch.cat([buf_feat_exp, pal_feats, txt_pal, pair_geom], dim=-1)
        pair_logits = self.pair_head(pair_in).squeeze(-1)
        pair_logits = pair_logits.masked_fill(~pallet_mask, float("-inf"))
        pair_prob = torch.sigmoid(pair_logits) * pallet_mask.float()

        # Count logits: use aggregated pallet features and prob stats
        pal_mask_f = pallet_mask.float().unsqueeze(-1)
        pal_sum = (pal_feats * pal_mask_f).sum(dim=1)
        prob_sum = pair_prob.sum(dim=1, keepdim=True)
        prob_mean = prob_sum / torch.clamp(pallet_mask.sum(dim=1, keepdim=True).float(), min=1.0)
        prob_max = pair_prob.max(dim=1, keepdim=True).values
        count_in = torch.cat([txt, target_buf_feat, pal_sum, prob_sum, prob_mean, prob_max], dim=1)
        count_logits = self.count_head(count_in)

        out = {
            "buffer_logits": buf_logits,
            "pair_logits": pair_logits,
            "pair_prob": pair_prob,
            "count_logits": count_logits,
            "chosen_idx": chosen_idx,
            "buffer_probs": buffer_probs,
        }
        return out


def compute_loss(model_out: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor], weights=(1.0, 0.5, 1.0)):
    buf_w, pair_w, count_w = weights
    loss = 0.0
    logs = {}
    if "buffer_label" in batch:
        target = batch["buffer_label"]
        buf_logits = model_out["buffer_logits"]
        loss_buf = F.cross_entropy(buf_logits, target)
        loss += buf_w * loss_buf
        logs["loss_buf"] = loss_buf.item()

    if "inside_labels" in batch:
        labels = batch["inside_labels"].float()
        mask = labels >= 0
        if mask.any():
            logits = model_out["pair_logits"]
            loss_pair = F.binary_cross_entropy_with_logits(logits[mask], labels[mask])
            loss += pair_w * loss_pair
            logs["loss_pair"] = loss_pair.item()

    if "count_label" in batch:
        logits = model_out["count_logits"]
        loss_cnt = F.cross_entropy(logits, batch["count_label"])
        loss += count_w * loss_cnt
        logs["loss_cnt"] = loss_cnt.item()

    logs["loss"] = loss.item()
    return loss, logs


@torch.no_grad()
def evaluate(model: CountResnetModel, loader: DataLoader, device: torch.device):
    model.eval()
    total = 0
    correct = 0
    buf_total = 0
    buf_correct = 0
    for batch in loader:
        if batch is None:
            continue
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.to(device)
        out = model(batch, use_pred_buffer=False)
        preds = out["count_logits"].argmax(dim=1)
        total += preds.numel()
        correct += (preds == batch["count_label"]).sum().item()
        buf_pred = out["buffer_probs"].argmax(dim=1)
        buf_total += buf_pred.numel()
        buf_correct += (buf_pred == batch["buffer_label"]).sum().item()
    return {
        "count_acc": correct / max(total, 1),
        "buffer_acc": buf_correct / max(buf_total, 1),
    }


def train_count_resnet(
    train_json: str,
    val_json: str,
    image_root: str,
    val_image_root: str | None,
    output: str,
    epochs: int = 3,
    batch_size: int = 8,
    lr: float = 3e-5,
    img_size: int = 224,
    max_buffers: int = 6,
    max_pallets: int = 12,
    device: str = "cuda",
    max_train: Optional[int] = None,
    max_val: Optional[int] = None,
    bert_model_name: str = "distilbert-base-uncased",
    freeze_backbone: bool = False,
    freeze_bert: bool = False,
):
    device_t = torch.device(device if torch.cuda.is_available() else "cpu")
    train_set = CountDataset(
        train_json,
        image_root=image_root,
        max_items=max_train,
        img_size=img_size,
        max_buffers=max_buffers,
        max_pallets=max_pallets,
        bert_model_name=bert_model_name,
    )
    val_image_root = val_image_root or image_root
    val_set = CountDataset(
        val_json,
        image_root=val_image_root,
        max_items=max_val,
        img_size=img_size,
        max_buffers=max_buffers,
        max_pallets=max_pallets,
        bert_model_name=bert_model_name,
    )
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=4, collate_fn=count_collate)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=4, collate_fn=count_collate)

    model = CountResnetModel(
        max_buffers=max_buffers,
        max_pallets=max_pallets,
        bert_model_name=bert_model_name,
        freeze_backbone=freeze_backbone,
        freeze_bert=freeze_bert,
    ).to(device_t)
    optim = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)

    best_acc = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        running_steps = 0
        progress = tqdm(train_loader, desc=f"Epoch {epoch} train", leave=False)
        for batch in progress:
            if batch is None:
                continue
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.to(device_t)
            out = model(batch, use_pred_buffer=False)
            loss, logs = compute_loss(out, batch)
            optim.zero_grad()
            loss.backward()
            optim.step()
            running_loss += loss.item()
            running_steps += 1
            progress.set_postfix(loss=f"{running_loss/max(running_steps, 1):.4f}")
        metrics = evaluate(model, val_loader, device_t)
        print(f"Epoch {epoch}: count_acc={metrics['count_acc']:.3f} buffer_acc={metrics['buffer_acc']:.3f}")
        if metrics["count_acc"] > best_acc:
            best_acc = metrics["count_acc"]
            state = {
                "state_dict": model.state_dict(),
                "config": {
                    "max_buffers": max_buffers,
                    "max_pallets": max_pallets,
                    "img_size": img_size,
                    "bert_model_name": bert_model_name,
                },
            }
            torch.save(state, output)
            print(f"Saved checkpoint to {output}")


def load_count_resnet(model_path: str, device: torch.device):
    state = torch.load(model_path, map_location=device)
    cfg = state.get("config", {})
    model = CountResnetModel(
        max_buffers=cfg.get("max_buffers", 6),
        max_pallets=cfg.get("max_pallets", 12),
        bert_model_name=cfg.get("bert_model_name", "distilbert-base-uncased"),
    ).to(device)
    model.load_state_dict(state["state_dict"] if "state_dict" in state else state)
    model.eval()
    model.device = device
    model.cfg = cfg
    return model


@torch.no_grad()
def predict_count_resnet(
    item: Dict,
    model: CountResnetModel,
    tokenizer,
    image_root: str,
    img_size: int = 224,
    max_buffers: int = 6,
    max_pallets: int = 12,
    device: Optional[torch.device] = None,
) -> str:
    device = device or getattr(model, "device", torch.device("cpu"))
    image_path = Path(image_root) / item["image"]
    image = Image.open(image_path).convert("RGB")
    W, H = image.size
    question = ""
    for turn in item.get("conversations", []):
        if turn.get("from") == "human":
            question = turn.get("value", "")
            break
    rles = item.get("rle", [])
    buffer_idxs, pallet_idxs, shelf_idxs = split_mask_roles(question, len(rles))
    centers = []
    areas = []
    masks = []
    for rle in rles:
        c, a, m = mask_center_area(rle)
        centers.append(c)
        areas.append(a)
        masks.append(m)
    buffer_map = [(idx, masks[idx], areas[idx], centers[idx]) for idx in buffer_idxs if idx < len(masks) and centers[idx] is not None]
    pallet_map = [(idx, masks[idx], areas[idx]) for idx in pallet_idxs if idx < len(masks)]
    if not buffer_map or not pallet_map:
        return "0"
    transform = build_transform(img_size)

    def build_tensor(map_list, max_len, is_buffer: bool):
        tensors = []
        geom = []
        for i, entry in enumerate(map_list[:max_len]):
            if is_buffer:
                _, msk, area, center = entry
            else:
                _, msk, area = entry
                center = None
            crop = masked_crop(image, msk)
            if crop is None:
                tensors.append(torch.zeros(3, img_size, img_size))
                geom.append([0.0, 0.0, 0.0])
                continue
            t = transform(crop)
            tensors.append(t)
            ys, xs = np.nonzero(msk)
            cx = float(xs.mean()) if xs.size else 0.0
            cy = float(ys.mean()) if ys.size else 0.0
            geom.append([cx / max(W, 1), cy / max(H, 1), area / max(W * H, 1)])
        if not tensors:
            return torch.zeros((max_len, 3, img_size, img_size)), torch.zeros((max_len, 3))
        c, h, w = tensors[0].shape
        out_img = torch.zeros((max_len, c, h, w))
        out_geom = torch.zeros((max_len, 3))
        for i in range(min(len(tensors), max_len)):
            out_img[i] = tensors[i]
            out_geom[i] = torch.tensor(geom[i], dtype=torch.float32)
        return out_img, out_geom

    buffer_imgs, buffer_geom = build_tensor(buffer_map, max_buffers, is_buffer=True)
    pallet_imgs, pallet_geom = build_tensor(pallet_map, max_pallets, is_buffer=False)

    # pair geom relative to first buffer placeholder (will be replaced after buffer choice)
    pair_geom_list = []
    buf_center = buffer_map[0][3]
    bx, by = buf_center if buf_center is not None else (0.0, 0.0)
    buf_area = max(buffer_map[0][2], 1.0)
    for idx, (_, pal_mask, pal_area) in enumerate(pallet_map[:max_pallets]):
        ys, xs = np.nonzero(pal_mask)
        cx = float(xs.mean()) if xs.size else 0.0
        cy = float(ys.mean()) if ys.size else 0.0
        dx = (cx - bx) / max(W, 1)
        dy = (cy - by) / max(H, 1)
        pair_geom_list.append([dx, dy, pal_area / buf_area, iou_from_masks(buffer_map[0][1], pal_mask)])
        pair_geom = torch.zeros((max_pallets, 4))
        for i in range(min(len(pair_geom_list), max_pallets)):
            pair_geom[i] = torch.tensor(pair_geom_list[i], dtype=torch.float32)

    enc = tokenizer(
        question,
        truncation=True,
        padding="max_length",
        max_length=128,
        return_tensors="pt",
    )
    batch = {
        "buffer_imgs": buffer_imgs.unsqueeze(0).to(device),
        "pallet_imgs": pallet_imgs.unsqueeze(0).to(device),
        "buffer_geom": buffer_geom.unsqueeze(0).to(device),
        "pallet_geom": pallet_geom.unsqueeze(0).to(device),
        "pair_geom": pair_geom.unsqueeze(0).to(device),
        "buffer_mask": torch.zeros(1, max_buffers, dtype=torch.bool, device=device),
        "pallet_mask": torch.zeros(1, max_pallets, dtype=torch.bool, device=device),
        "input_ids": enc["input_ids"].to(device),
        "attention_mask": enc["attention_mask"].to(device),
    }
    batch["buffer_mask"][0, : min(len(buffer_map), max_buffers)] = True
    batch["pallet_mask"][0, : min(len(pallet_map), max_pallets)] = True

    # First pass to choose buffer (pair geom is not used for buffer logits, so zeros are fine)
    out_select = model(batch, use_pred_buffer=True)
    chosen_idx = out_select["chosen_idx"]

    # Recompute pair geom relative to chosen buffer
    buf_idx = int(chosen_idx.item())
    if buf_idx >= len(buffer_map):
        return "0"
    buf_mask = buffer_map[buf_idx][1]
    buf_center = buffer_map[buf_idx][3]
    buf_area = max(buffer_map[buf_idx][2], 1.0)
    bx, by = buf_center if buf_center is not None else (0.0, 0.0)
    pair_geom_list = []
    for _, pal_mask, pal_area in pallet_map[:max_pallets]:
        ys, xs = np.nonzero(pal_mask)
        cx = float(xs.mean()) if xs.size else 0.0
        cy = float(ys.mean()) if ys.size else 0.0
        dx = (cx - bx) / max(W, 1)
        dy = (cy - by) / max(H, 1)
        pair_geom_list.append([dx, dy, pal_area / buf_area, iou_from_masks(buf_mask, pal_mask)])
    pair_geom = torch.zeros((max_pallets, 4))
    for i in range(min(len(pair_geom_list), max_pallets)):
        pair_geom[i] = torch.tensor(pair_geom_list[i], dtype=torch.float32)
    batch["pair_geom"] = pair_geom.unsqueeze(0).to(device)
    batch["buffer_label"] = chosen_idx  # force this buffer

    out = model(batch, use_pred_buffer=False)
    count_pred = out["count_logits"].argmax(dim=1).item()
    return str(count_pred)


def main():
    parser = argparse.ArgumentParser(description="Train count head with BERT + ResNet.")
    parser.add_argument("--train_json", required=True, help="Path to train.json")
    parser.add_argument("--val_json", required=True, help="Path to val.json")
    parser.add_argument("--image_root", required=True, help="Path to images folder (train/images)")
    parser.add_argument(
        "--val_image_root",
        type=str,
        default=None,
        help="Optional val images folder (defaults to --image_root); use DLCV_Final1/val/images for val split.",
    )
    parser.add_argument("--output", required=True, help="Checkpoint output path")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--max_buffers", type=int, default=6)
    parser.add_argument("--max_pallets", type=int, default=12)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--max_train", type=int, default=None, help="Optional limit for debug")
    parser.add_argument("--max_val", type=int, default=None, help="Optional limit for debug")
    parser.add_argument("--bert_model_name", type=str, default="distilbert-base-uncased")
    parser.add_argument("--freeze_backbone", action="store_true")
    parser.add_argument("--freeze_bert", action="store_true")
    args = parser.parse_args()
    train_count_resnet(
        train_json=args.train_json,
        val_json=args.val_json,
        image_root=args.image_root,
        val_image_root=args.val_image_root,
        output=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        img_size=args.img_size,
        max_buffers=args.max_buffers,
        max_pallets=args.max_pallets,
        device=args.device,
        max_train=args.max_train,
        max_val=args.max_val,
        bert_model_name=args.bert_model_name,
        freeze_backbone=args.freeze_backbone,
        freeze_bert=args.freeze_bert,
    )


if __name__ == "__main__":
    main()
