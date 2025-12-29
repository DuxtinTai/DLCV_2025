"""
Distance estimation head following the ICCVW 2025 winning solution:
- ResNet-50 backbone with 5-channel input (RGB + two binary masks).
- Trained with an L2 regression loss on absolute distance (meters).
- Optional small-distance model for <3m with cascade at inference.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torchvision.transforms import InterpolationMode
from tqdm import tqdm

from .data_utils import stream_json_array

try:
    from pycocotools import mask as mask_utils
except ImportError as exc:
    raise ImportError(
        "pycocotools is required for distance estimation. Install via `pip install pycocotools`."
    ) from exc


def _default_img_transform(img_size: int) -> transforms.Compose:
    """Image transform with ImageNet normalization."""
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size), interpolation=InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def _mask_transform(img_size: int) -> transforms.Compose:
    """Nearest-neighbor resize to preserve binary masks."""
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size), interpolation=InterpolationMode.NEAREST),
            transforms.ToTensor(),
        ]
    )


def _decode_mask(rle: Dict) -> np.ndarray:
    mask = mask_utils.decode(rle)
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    return mask.astype(np.uint8)


def _parse_distance(value: str | float | int | None) -> Optional[float]:
    """Parse distance string/number to float meters; returns None if invalid."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).strip())
    except Exception:
        return None


@dataclass
class DistanceSample:
    tensor: torch.Tensor  # (5, H, W)
    target: torch.Tensor  # scalar


class DistanceDataset(Dataset):
    """Dataset that yields (5ch tensor, distance in meters)."""

    def __init__(
        self,
        json_path: str,
        image_root: str,
        max_items: Optional[int] = None,
        img_size: int = 224,
        max_distance: Optional[float] = None,
    ):
        items = []
        for item in stream_json_array(json_path, max_items=max_items):
            if item.get("category") != "distance":
                continue
            dist = _parse_distance(item.get("normalized_answer"))
            if dist is None:
                continue
            if max_distance is not None and dist > max_distance:
                continue
            items.append(item)
        self.items = items
        self.image_root = Path(image_root)
        self.img_t = _default_img_transform(img_size)
        self.mask_t = _mask_transform(img_size)
        self.img_size = img_size

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Optional[DistanceSample]:
        item = self.items[idx]
        image_path = self.image_root / item["image"]
        try:
            image = Image.open(image_path).convert("RGB")
        except (OSError, FileNotFoundError):
            return None
        rles = item.get("rle", [])
        if len(rles) < 2:
            return None
        try:
            mask_a = _decode_mask(rles[0])
            mask_b = _decode_mask(rles[1])
        except Exception:
            return None

        img_tensor = self.img_t(image)
        mask_a_t = self.mask_t(Image.fromarray(mask_a * 255)).squeeze(0)
        mask_b_t = self.mask_t(Image.fromarray(mask_b * 255)).squeeze(0)

        tensor = torch.cat([img_tensor, mask_a_t.unsqueeze(0), mask_b_t.unsqueeze(0)], dim=0)
        target_val = _parse_distance(item.get("normalized_answer"))
        if target_val is None:
            return None
        target = torch.tensor(target_val, dtype=torch.float32)
        return DistanceSample(tensor=tensor, target=target)


def distance_collate(batch: Iterable[Optional[DistanceSample]]) -> Optional[Dict[str, torch.Tensor]]:
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    tensors = torch.stack([b.tensor for b in batch], dim=0)
    targets = torch.stack([b.target for b in batch], dim=0)
    return {"inputs": tensors, "targets": targets}


class DistanceResnet(nn.Module):
    """ResNet-50 regressor with 5-channel input and 1D output."""

    def __init__(self, backbone: str = "resnet50", pretrained: bool = True):
        super().__init__()
        weights = None
        if pretrained:
            try:
                weights = models.ResNet50_Weights.IMAGENET1K_V2
            except Exception:
                try:
                    weights = models.ResNet50_Weights.IMAGENET1K_V1
                except Exception:
                    weights = None
        base = models.resnet50(weights=weights)
        conv1 = base.conv1
        new_conv1 = nn.Conv2d(5, conv1.out_channels, kernel_size=conv1.kernel_size, stride=conv1.stride, padding=conv1.padding, bias=False)
        with torch.no_grad():
            new_conv1.weight[:, :3] = conv1.weight
            if conv1.weight.shape[1] >= 1:
                mean_extra = conv1.weight.mean(dim=1, keepdim=True)
                new_conv1.weight[:, 3:] = mean_extra[:, :2]
            else:
                nn.init.kaiming_normal_(new_conv1.weight[:, 3:], mode="fan_out", nonlinearity="relu")
        base.conv1 = new_conv1
        base.fc = nn.Linear(base.fc.in_features, 1)
        self.backbone = base

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x).squeeze(1)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    mse_sum = 0.0
    absrel_sum = 0.0
    acc10 = 0
    total = 0
    with torch.no_grad():
        for batch in loader:
            if batch is None:
                continue
            inputs = batch["inputs"].to(device)
            targets = batch["targets"].to(device)
            preds = torch.relu(model(inputs))
            mse_sum += torch.mean((preds - targets) ** 2).item() * inputs.size(0)
            absrel_sum += torch.sum(torch.abs(preds - targets) / torch.clamp_min(targets, 1e-3)).item()
            total += inputs.size(0)
            acc10 += torch.sum(torch.abs(preds - targets) <= (0.1 * torch.clamp_min(targets, 1e-3))).item()
    if total == 0:
        return {"rmse": float("inf"), "absrel": float("inf"), "acc10": 0.0, "count": 0}
    rmse = math.sqrt(mse_sum / total)
    absrel = absrel_sum / total
    acc10 = float(acc10) / total
    return {"rmse": rmse, "absrel": absrel, "acc10": acc10, "count": total}


def train_distance_resnet(
    train_json: str,
    val_json: str,
    image_root: str,
    output: str,
    val_image_root: Optional[str] = None,
    epochs: int = 5,
    batch_size: int = 32,
    lr: float = 1e-4,
    img_size: int = 224,
    device: str = "cuda",
    max_train: Optional[int] = None,
    max_val: Optional[int] = None,
    max_distance_small: Optional[float] = None,
    freeze_backbone: bool = False,
) -> None:
    device_t = torch.device(device)
    val_root = val_image_root if val_image_root is not None else image_root
    train_ds = DistanceDataset(train_json, image_root=image_root, max_items=max_train, img_size=img_size, max_distance=max_distance_small)
    val_ds = DistanceDataset(val_json, image_root=val_root, max_items=max_val, img_size=img_size, max_distance=max_distance_small)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, collate_fn=distance_collate)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=4, collate_fn=distance_collate)

    model = DistanceResnet(pretrained=True).to(device_t)
    model.img_size = img_size
    if freeze_backbone:
        for name, param in model.backbone.named_parameters():
            if not name.startswith("fc"):
                param.requires_grad = False
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    criterion = nn.MSELoss()

    best_rmse = float("inf")
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        batches = 0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}"):
            if batch is None:
                continue
            inputs = batch["inputs"].to(device_t)
            targets = batch["targets"].to(device_t)
            preds = model(inputs)
            loss = criterion(preds, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            batches += 1
        val_metrics = evaluate(model, val_loader, device_t)
        avg_loss = running_loss / max(batches, 1)
        print(f"Epoch {epoch}: train_loss={avg_loss:.4f} val_rmse={val_metrics['rmse']:.3f} acc10={val_metrics['acc10']:.3f}")
        ckpt = {
            "state_dict": model.state_dict(),
            "img_size": img_size,
            "val_metrics": val_metrics,
            "freeze_backbone": freeze_backbone,
        }
        torch.save(ckpt, Path(output))
        if val_metrics["rmse"] < best_rmse:
            best_rmse = val_metrics["rmse"]
            torch.save(ckpt, Path(output).with_suffix(".best.pt"))
            print(f"Saved improved checkpoint to {Path(output).with_suffix('.best.pt')}")


def load_distance_resnet(path: str, device: Optional[torch.device] = None) -> nn.Module:
    device = device or torch.device("cpu")
    state = torch.load(path, map_location=device)
    img_size = state.get("img_size", 224)
    model = DistanceResnet(pretrained=False)
    model.load_state_dict(state["state_dict"] if "state_dict" in state else state)
    model.img_size = img_size
    model.device = device
    model.to(device).eval()
    return model


def _build_input_from_item(
    item: Dict,
    image_root: Path,
    img_size: int,
) -> Optional[torch.Tensor]:
    rles = item.get("rle", [])
    if len(rles) < 2:
        return None
    image_path = image_root / item["image"]
    try:
        image = Image.open(image_path).convert("RGB")
    except (OSError, FileNotFoundError):
        return None
    try:
        mask_a = _decode_mask(rles[0])
        mask_b = _decode_mask(rles[1])
    except Exception:
        return None
    img_t = _default_img_transform(img_size)
    mask_t = _mask_transform(img_size)
    img_tensor = img_t(image)
    mask_a_t = mask_t(Image.fromarray(mask_a * 255)).squeeze(0)
    mask_b_t = mask_t(Image.fromarray(mask_b * 255)).squeeze(0)
    return torch.cat([img_tensor, mask_a_t.unsqueeze(0), mask_b_t.unsqueeze(0)], dim=0)


def predict_distance_resnet(
    item: Dict,
    model: nn.Module,
    image_root: str,
    img_size: Optional[int] = None,
    device: Optional[torch.device] = None,
    small_model: Optional[nn.Module] = None,
    small_threshold: float = 3.0,
) -> str:
    """
    Predict distance using a trained model; cascade to `small_model` when the first
    prediction is below `small_threshold` (meters) as in the paper.
    """
    device = device or getattr(model, "device", torch.device("cpu"))
    if img_size is None:
        img_size = getattr(model, "img_size", 224)
    tensor = _build_input_from_item(item, Path(image_root), img_size)
    if tensor is None:
        return "0.00"
    tensor = tensor.unsqueeze(0).to(device)
    model.eval()
    with torch.no_grad():
        pred = torch.relu(model(tensor)).squeeze(0).item()
    if small_model is not None and pred < small_threshold:
        sm_device = getattr(small_model, "device", device)
        small_model.eval()
        with torch.no_grad():
            pred = torch.relu(small_model(tensor.to(sm_device))).squeeze(0).item()
    return f"{pred:.2f}"


def main():
    parser = argparse.ArgumentParser(description="Train distance estimation ResNet (RGB + masks).")
    parser.add_argument("--train_json", required=True, help="Path to train.json")
    parser.add_argument("--val_json", required=True, help="Path to val.json")
    parser.add_argument("--image_root", required=True, help="Path to train images folder")
    parser.add_argument("--val_image_root", type=str, default=None, help="Optional path to val images folder (defaults to image_root).")
    parser.add_argument("--output", required=True, help="Checkpoint output path")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--max_train", type=int, default=None, help="Optional train subset for debug")
    parser.add_argument("--max_val", type=int, default=None, help="Optional val subset for debug")
    parser.add_argument("--max_distance_small", type=float, default=None, help="Optional cap to train a <3m specialist")
    parser.add_argument("--freeze_backbone", action="store_true")
    args = parser.parse_args()
    train_distance_resnet(
        train_json=args.train_json,
        val_json=args.val_json,
        image_root=args.image_root,
        val_image_root=args.val_image_root,
        output=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        img_size=args.img_size,
        device=args.device,
        max_train=args.max_train,
        max_val=args.max_val,
        max_distance_small=args.max_distance_small,
        freeze_backbone=args.freeze_backbone,
    )


if __name__ == "__main__":
    main()
