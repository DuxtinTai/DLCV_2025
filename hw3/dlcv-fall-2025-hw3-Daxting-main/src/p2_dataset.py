#!/usr/bin/env python3

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

import torch
from torch.utils.data import Dataset
from PIL import Image

from tokenization_qwen3 import Qwen3Tokenizer

try:
    from .p2_vision import get_image_transform, DEFAULT_VIT_MODEL
except ImportError:  # pragma: no cover - fallback when running as script
    from p2_vision import get_image_transform, DEFAULT_VIT_MODEL


@dataclass
class DatasetConfig:
    annotations_path: Path
    vocab_path: Path
    merges_path: Path
    max_length: int = 128
    images_root: Optional[Path] = None
    vision_model: str = DEFAULT_VIT_MODEL
    is_train: bool = False
    image_token_count: int = 4
    clip_preprocess: Optional[Callable[[Image.Image], torch.Tensor]] = None
    return_image_names: bool = False


class CaptionDataset(Dataset):
    """
    Minimal COCO-style caption dataset for teacher-forced language modeling.
    """

    def __init__(self, cfg: DatasetConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tokenizer = Qwen3Tokenizer(
            vocab_file=str(cfg.vocab_path),
            merges_file=str(cfg.merges_path),
        )
        self.images_root = cfg.images_root
        if self.images_root is not None and not self.images_root.exists():
            raise FileNotFoundError(f"Images root not found: {self.images_root}")
        self.image_transform = get_image_transform(cfg.vision_model, is_train=cfg.is_train)
        self.clip_preprocess = cfg.clip_preprocess
        self.image_token_count = max(1, int(cfg.image_token_count))
        self.return_image_names = cfg.return_image_names

        with open(cfg.annotations_path, "r", encoding="utf-8") as f:
            annotations = json.load(f)

        id_to_name = {
            item["id"]: item["file_name"].replace(".jpg", "")
            for item in annotations["images"]
        }

        records: List[Dict[str, str]] = []
        for ann in annotations["annotations"]:
            image_name = id_to_name[ann["image_id"]]
            caption = ann["caption"]
            records.append(
                {"image_name": image_name, "caption": caption}
            )

        self.records = records
        self.pad_id = self.tokenizer.encoder[self.tokenizer.pad_token]
        self.bos_id = self.tokenizer.encoder["<|im_start|>"]
        self.eos_id = self.tokenizer.encoder["<|im_end|>"]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        rec = self.records[index]
        tokens = self.encode_caption(rec["caption"])
        sample = {
            "input_ids": torch.tensor(tokens, dtype=torch.long),
            "labels": torch.tensor(tokens, dtype=torch.long),
            "image_name": rec["image_name"],
            "caption_text": rec["caption"],
        }
        if self.images_root is not None:
            image_path = self.images_root / f"{rec['image_name']}.jpg"
            if not image_path.exists():
                raise FileNotFoundError(f"Image not found: {image_path}")
            image = Image.open(image_path).convert("RGB")
            sample["pixel_values"] = self.image_transform(image)
            if self.clip_preprocess is not None:
                sample["clip_pixel_values"] = self.clip_preprocess(image)
        return sample

    def encode_caption(self, caption: str) -> List[int]:
        tokens = self.tokenizer.encode(caption.strip())
        max_text = self.cfg.max_length - (self.image_token_count + 2)
        if max_text <= 0:
            raise ValueError("max_length too small for configured image_token_count.")
        tokens = tokens[:max_text]
        prefix = [self.pad_id] * self.image_token_count + [self.bos_id]
        return prefix + tokens + [self.eos_id]

    def decode_tokens(self, token_ids: List[int]) -> str:
        tokens = [tid for tid in token_ids if tid not in {self.pad_id, self.bos_id}]
        if tokens and tokens[-1] == self.eos_id:
            tokens = tokens[:-1]
        return self.tokenizer.decode(tokens).strip()

    def collate_fn(self, batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        max_len = max(item["input_ids"].size(0) for item in batch)
        max_len = min(max_len, self.cfg.max_length)

        batch_size = len(batch)
        input_tensor = torch.full((batch_size, max_len), self.pad_id, dtype=torch.long)
        label_tensor = torch.full_like(input_tensor, self.pad_id)
        attn_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
        clip_pixels = []
        pixel_values = []
        captions: List[str] = []
        image_names: List[str] = []

        for idx, item in enumerate(batch):
            ids = item["input_ids"][:max_len]
            length = ids.size(0)
            input_tensor[idx, :length] = ids
            label_tensor[idx, :length] = ids
            label_tensor[idx, : self.image_token_count] = self.pad_id
            attn_mask[idx, :length] = 1
            if "pixel_values" in item:
                pixel_values.append(item["pixel_values"])
            if "clip_pixel_values" in item:
                clip_pixels.append(item["clip_pixel_values"])
            captions.append(item.get("caption_text", ""))
            image_names.append(item.get("image_name", ""))

        batch_dict = {
            "input_ids": input_tensor,
            "labels": label_tensor,
            "attention_mask": attn_mask,
            "caption_texts": captions,
            "image_names": image_names,
        }
        if pixel_values:
            batch_dict["pixel_values"] = torch.stack(pixel_values, dim=0)
        if clip_pixels:
            batch_dict["clip_pixel_values"] = torch.stack(clip_pixels, dim=0)
        return batch_dict
