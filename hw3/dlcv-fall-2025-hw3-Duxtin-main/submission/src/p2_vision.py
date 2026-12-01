#!/usr/bin/env python3

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional, Tuple

import torch
from torch import nn
from torchvision import transforms

try:
    import timm
    from timm.data import create_transform, resolve_data_config
except ImportError:  # pragma: no cover
    timm = None


DEFAULT_VIT_MODEL = "vit_base_patch16_224"

FALLBACK_TRANSFORM = transforms.Compose(
    [
        transforms.Resize(224),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


@dataclass
class VisionBackboneConfig:
    model_name: str = DEFAULT_VIT_MODEL
    pretrained: bool = True
    trainable: bool = False
    weights_path: Optional[str] = None


@lru_cache(maxsize=None)
def get_image_transform(model_name: str = DEFAULT_VIT_MODEL, is_train: bool = False):
    if timm is None:
        if is_train:
            return transforms.Compose(
                [
                    transforms.Resize(256),
                    transforms.RandomCrop(224),
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ]
            )
        return FALLBACK_TRANSFORM

    try:
        dummy_model = timm.create_model(model_name, pretrained=False, num_classes=0, global_pool="avg")
        data_cfg = resolve_data_config({}, model=dummy_model)
        transform = create_transform(
            **data_cfg,
            is_training=is_train,
        )
        del dummy_model
        return transform
    except Exception as exc:  # pragma: no cover - should rarely happen
        print(f"[WARN] Failed to create timm transform for {model_name}: {exc}")
        return FALLBACK_TRANSFORM


def build_image_backbone(
    hidden_size: int,
    device: torch.device,
    cfg: VisionBackboneConfig,
) -> Tuple[nn.Module, nn.Module]:
    weights_path = Path(cfg.weights_path).expanduser() if cfg.weights_path else None

    # 直接檢查本地路徑,不再嘗試下載
    def _ensure_weights(path: Path | None) -> Path | None:
        if path is None:
            return None
        if path.exists():
            return path
        # 如果指定的路徑不存在,嘗試尋找 pytorch_model.bin
        fallback = path.parent / "pytorch_model.bin"
        if fallback.exists():
            print(f"[INFO] Using fallback weights at {fallback}")
            return fallback
        print(f"[WARN] ViT weights not found at {path}")
        return path

    weights_path = _ensure_weights(weights_path)

    def _load_local_weights(module: nn.Module) -> bool:
        if weights_path is None:
            return False
        if not weights_path.exists():
            print(f"[WARN] Specified ViT weights not found at {weights_path}")
            return False
        try:
            state = torch.load(weights_path, map_location="cpu", weights_only=True)
        except TypeError:
            state = torch.load(weights_path, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
            state = state["state_dict"]
        if not isinstance(state, dict):
            print(f"[WARN] Unsupported ViT checkpoint format at {weights_path}")
            return False
        missing, unexpected = module.load_state_dict(state, strict=False)
        loaded_count = len(state) - len(unexpected)
        if loaded_count == 0:
            print(f"[WARN] No overlapping keys when loading ViT weights from {weights_path}")
            return False
        if missing:
            preview = ", ".join(missing[:5])
            print(f"[WARN] Missing keys when loading ViT weights: {preview}{'...' if len(missing) > 5 else ''}")
        if unexpected:
            preview = ", ".join(unexpected[:5])
            print(f"[WARN] Unexpected keys in ViT weights: {preview}{'...' if len(unexpected) > 5 else ''}")
        print(f"[INFO] Loaded ViT weights from {weights_path}")
        return True

    if timm is None:
        print("[WARN] timm not available - falling back to simple pixel encoder.")

        class SimpleEncoder(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                x = torch.nn.functional.interpolate(x, size=(32, 32), mode="bilinear", align_corners=False)
                return x.flatten(start_dim=1)

        encoder = SimpleEncoder()
        embed_dim = 3 * 32 * 32
    else:
        use_pretrained = cfg.pretrained and weights_path is None
        try:
            encoder = timm.create_model(
                cfg.model_name,
                pretrained=use_pretrained,
                num_classes=0,
                global_pool="avg",
            )
        except Exception as exc:  # pragma: no cover
            print(f"[WARN] Failed to load timm model {cfg.model_name} with pretrained={cfg.pretrained}: {exc}")
            try:
                encoder = timm.create_model(
                    cfg.model_name,
                    pretrained=False,
                    num_classes=0,
                    global_pool="avg",
                )
                print(f"[INFO] Loaded {cfg.model_name} with random initialization instead.")
            except Exception as inner_exc:  # pragma: no cover
                print(f"[WARN] Could not instantiate {cfg.model_name}: {inner_exc}; using simple pixel encoder.")

                class SimpleEncoder(nn.Module):
                    def forward(self, x: torch.Tensor) -> torch.Tensor:
                        x = torch.nn.functional.interpolate(x, size=(32, 32), mode="bilinear", align_corners=False)
                        return x.flatten(start_dim=1)

                encoder = SimpleEncoder()
                embed_dim = 3 * 32 * 32
            else:
                embed_dim = getattr(encoder, "num_features", None) or getattr(encoder, "embed_dim")
        else:
            embed_dim = getattr(encoder, "num_features", None) or getattr(encoder, "embed_dim")

    if not cfg.trainable:
        for param in encoder.parameters():
            param.requires_grad_(False)
        encoder.eval()

    if (
        timm is not None
        and isinstance(encoder, nn.Module)
        and weights_path is not None
        and encoder.__class__.__module__.startswith("timm")
    ):
        if not _load_local_weights(encoder):
            print("[WARN] Failed to apply local ViT weights; continuing with current initialization.")
    encoder.to(device)

    projector = nn.Sequential(
        nn.Linear(embed_dim, hidden_size),
        nn.GELU(),
        nn.LayerNorm(hidden_size),
    ).to(device)

    return encoder, projector
