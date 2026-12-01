#!/usr/bin/env python3

from __future__ import annotations

import argparse
import gzip
import io
import json
import math
import os
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

import sys

try:
    import clip  # type: ignore
except ImportError:  # pragma: no cover
    clip = None

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from decoder import Config, Decoder

from p2_dataset import CaptionDataset, DatasetConfig
from p2_lora import LoRAConfig, apply_lora, lora_state_dict, load_lora_state_dict
from p2_multimodal import (
    build_attention_bias,
    build_attention_mask,
    pooled_text_representation,
    stitch_embeddings,
)

try:
    from .p2_vision import (
        DEFAULT_VIT_MODEL,
        VisionBackboneConfig,
        build_image_backbone,
    )
except ImportError:  # pragma: no cover - fallback when running as script
    from p2_vision import DEFAULT_VIT_MODEL, VisionBackboneConfig, build_image_backbone


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune decoder with LoRA (Problem 2)")
    parser.add_argument("--train_json", type=Path, default=Path("hw3_data/p2_data/train.json"))
    parser.add_argument("--val_json", type=Path, default=Path("hw3_data/p2_data/val.json"))
    parser.add_argument("--images_root", type=Path, default=Path("hw3_data/p2_data/images"))
    parser.add_argument("--vocab", type=Path, default=Path("vocab.json"))
    parser.add_argument("--merges", type=Path, default=Path("merges.txt"))
    parser.add_argument("--base_checkpoint", type=Path, default=Path("hw3_data/p2_data/decoder_model.bin"))
    parser.add_argument("--vit_weights", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=Path("checkpoints/p2_lora"))

    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=None, help="Deprecated legacy lr. Use --lr_lora instead.")
    parser.add_argument("--lr_lora", type=float, default=2e-4)
    parser.add_argument("--lr_projector", type=float, default=8e-4)
    parser.add_argument("--lr_vit", type=float, default=8e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_steps", type=int, default=None)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_val_samples", type=int, default=None)
    parser.add_argument("--grad_accum_steps", type=int, default=2)
    parser.add_argument("--vit_model", type=str, default=DEFAULT_VIT_MODEL)
    vit_pretrained = parser.add_mutually_exclusive_group()
    vit_pretrained.add_argument("--vit_pretrained", dest="vit_pretrained", action="store_true")
    vit_pretrained.add_argument("--vit_random_init", dest="vit_pretrained", action="store_false")
    parser.set_defaults(vit_pretrained=True)
    vit_trainable = parser.add_mutually_exclusive_group()
    vit_trainable.add_argument("--vit_trainable", dest="vit_trainable", action="store_true")
    vit_trainable.add_argument("--vit_frozen", dest="vit_trainable", action="store_false")
    parser.set_defaults(vit_trainable=False)

    parser.add_argument("--lora_rank", type=int, default=4)
    parser.add_argument("--lora_alpha", type=float, default=8.0)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora_rank_distribution",
        type=str,
        default="self_attn.q_proj:0.55,self_attn.v_proj:0.3,self_attn.o_proj:0.15",
        help="Relative weights (module:share) used to rebalance attention LoRA ranks.",
    )
    parser.add_argument(
        "--lora_rank_overrides",
        type=str,
        default="",
        help="Absolute overrides module:rank (comma separated). Takes precedence over distribution.",
    )
    parser.add_argument("--alpha_multiplier", type=float, default=2.0, help="Scales LoRA alpha as rank*multiplier.")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--resume_lora", type=Path, default=None, help="Existing LoRA checkpoint to resume from.")
    parser.add_argument("--label_smoothing", type=float, default=0.1)
    parser.add_argument("--clip_loss_weight", type=float, default=0.1)
    parser.add_argument("--clip_model", type=str, default="ViT-B/32")
    parser.add_argument("--clip_device", type=str, default=None)
    parser.add_argument("--image_token_count", type=int, default=4)
    parser.add_argument("--visual_bias_beta", type=float, default=0.4)
    amp_group = parser.add_mutually_exclusive_group()
    amp_group.add_argument("--amp", dest="use_amp", action="store_true")
    amp_group.add_argument("--no-amp", dest="use_amp", action="store_false")
    parser.set_defaults(use_amp=True)

    return parser.parse_args()


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def resolve_device(requested: str | None) -> torch.device:
    if requested is None or requested.lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    requested = requested.lower()
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print("[WARN] CUDA requested but not available; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(requested)


def build_model(base_checkpoint: Path, lora_cfg: LoRAConfig, device: torch.device) -> Decoder:
    model = Decoder(Config())
    try:
        state_dict = torch.load(base_checkpoint, map_location="cpu", weights_only=True)
    except (TypeError, RuntimeError):
        state_dict = torch.load(base_checkpoint, map_location="cpu")
    model.load_state_dict(state_dict, strict=True)
    for param in model.parameters():
        param.requires_grad_(False)
    apply_lora(model, lora_cfg)
    model.to(device)
    return model


def create_dataloaders(args: argparse.Namespace, clip_preprocess=None) -> Dict[str, DataLoader]:
    cfg_train = DatasetConfig(
        annotations_path=args.train_json,
        vocab_path=args.vocab,
        merges_path=args.merges,
        max_length=args.max_length,
        images_root=args.images_root / "train",
        vision_model=args.vit_model,
        is_train=True,
        image_token_count=args.image_token_count,
        clip_preprocess=clip_preprocess,
        return_image_names=True,
    )
    cfg_val = DatasetConfig(
        annotations_path=args.val_json,
        vocab_path=args.vocab,
        merges_path=args.merges,
        max_length=args.max_length,
        images_root=args.images_root / "val",
        vision_model=args.vit_model,
        is_train=False,
        image_token_count=args.image_token_count,
        clip_preprocess=clip_preprocess if args.clip_loss_weight > 0 else None,
        return_image_names=True,
    )
    train_dataset = CaptionDataset(cfg_train)
    val_dataset = CaptionDataset(cfg_val)
    train_collate = train_dataset.collate_fn
    val_collate = val_dataset.collate_fn
    if args.max_train_samples is not None:
        indices = list(range(min(len(train_dataset), args.max_train_samples)))
        train_dataset = torch.utils.data.Subset(train_dataset, indices)
        train_collate = train_dataset.dataset.collate_fn
    if args.max_val_samples is not None:
        indices = list(range(min(len(val_dataset), args.max_val_samples)))
        val_dataset = torch.utils.data.Subset(val_dataset, indices)
        val_collate = val_dataset.dataset.collate_fn

    num_workers = max(0, args.num_workers)
    loaders = {
        "train": DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=train_collate,
            num_workers=num_workers,
            drop_last=False,
        ),
        "val": DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=val_collate,
            num_workers=num_workers,
            drop_last=False,
        ),
    }
    return loaders


def compute_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    shift_logits = logits[:, :-1].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=ignore_index,
        label_smoothing=label_smoothing,
    )
    return loss


def count_trainable_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def total_trainable_parameters(*modules: nn.Module) -> int:
    total = 0
    for module in modules:
        if module is None:
            continue
        total += count_trainable_parameters(module)
    return total


def _parse_mapping(text: str, cast_type) -> Dict[str, float]:
    mapping: Dict[str, float] = {}
    if not text:
        return mapping
    for chunk in text.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if ":" not in chunk:
            raise ValueError(f"Malformed mapping entry: '{chunk}'")
        key, value = chunk.split(":", 1)
        key = key.strip()
        if not key:
            continue
        mapping[key] = cast_type(value.strip())
    return mapping


def allocate_rank_overrides(base_rank: int, ratios: Dict[str, float]) -> Dict[str, int]:
    overrides: Dict[str, int] = {}
    modules = [(k, v) for k, v in ratios.items() if v > 0]
    if not modules or base_rank <= 0:
        return overrides
    total_slots = base_rank * len(modules)
    remaining_slots = total_slots
    remaining_weight = sum(v for _, v in modules)
    for idx, (name, weight) in enumerate(modules):
        if idx == len(modules) - 1:
            value = max(1, remaining_slots)
        else:
            share = weight / max(1e-6, remaining_weight)
            value = max(1, int(round(share * remaining_slots)))
            remaining_slots -= value
            remaining_weight -= weight
        overrides[name] = value
    return overrides


def build_rank_overrides(args: argparse.Namespace) -> Dict[str, int]:
    ratio_overrides = allocate_rank_overrides(args.lora_rank, _parse_mapping(args.lora_rank_distribution, float))
    absolute_overrides = {k: max(1, int(v)) for k, v in _parse_mapping(args.lora_rank_overrides, int).items()}
    ratio_overrides.update(absolute_overrides)
    return ratio_overrides


def clip_contrastive_loss(
    text_repr: torch.Tensor,
    image_feats: torch.Tensor,
    logit_scale: float,
) -> torch.Tensor:
    sim = torch.matmul(text_repr, image_feats.transpose(0, 1)) * logit_scale
    targets = torch.arange(sim.size(0), device=sim.device)
    loss_i = F.cross_entropy(sim, targets)
    loss_t = F.cross_entropy(sim.transpose(0, 1), targets)
    return 0.5 * (loss_i + loss_t)


def load_packed_state(payload):
    if payload is None:
        return None
    if isinstance(payload, (bytes, bytearray)):
        buffer = io.BytesIO(gzip.decompress(payload))
        state = torch.load(buffer, map_location="cpu")
    else:
        state = payload
    if isinstance(state, dict) and state.get("quantized"):
        tensors = {}
        for name, meta in state.get("tensors", {}).items():
            arr = np.frombuffer(meta["data"], dtype=np.int8).astype(np.float32)
            arr = arr.reshape(meta["shape"]) * float(meta["scale"])
            tensors[name] = torch.from_numpy(arr).to(dtype=torch.float16)
        return tensors
    return state


def load_module_state(module: nn.Module, state_dict: Dict[str, torch.Tensor]) -> None:
    target_state = module.state_dict()
    casted = {}
    for key, value in state_dict.items():
        if key not in target_state:
            continue
        casted[key] = value.to(dtype=target_state[key].dtype)
    module.load_state_dict(casted, strict=False)


def load_compressed_state(model: nn.Module, state_dict: Dict[str, torch.Tensor]) -> None:
    load_lora_state_dict(model, state_dict, strict=False)


def main():
    args = parse_args()
    if args.lr is not None:
        args.lr_lora = args.lr
    set_seed(args.seed)
    device = resolve_device(args.device)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    use_clip_loss = args.clip_loss_weight > 0
    clip_model = None
    clip_preprocess = None
    clip_device = None
    clip_logit_scale = 1.0
    if use_clip_loss:
        if clip is None:
            raise RuntimeError("clip package is required when --clip_loss_weight > 0.")
        clip_device = torch.device(args.clip_device or ("cuda" if torch.cuda.is_available() else "cpu"))
        clip_model, clip_preprocess = clip.load(args.clip_model, device=clip_device, jit=False)
        clip_model.eval()
        clip_logit_scale = float(clip_model.logit_scale.exp().item())

    loaders = create_dataloaders(args, clip_preprocess)

    rank_overrides = build_rank_overrides(args)
    alpha_multiplier = args.alpha_multiplier if args.alpha_multiplier and args.alpha_multiplier > 0 else None
    lora_alpha = None if alpha_multiplier is not None else args.lora_alpha
    lora_cfg = LoRAConfig(
        rank=args.lora_rank,
        alpha=lora_alpha,
        dropout=args.lora_dropout,
        rank_overrides=rank_overrides,
        alpha_multiplier=alpha_multiplier,
    )
    model = build_model(args.base_checkpoint, lora_cfg, device)

    vit_cfg = VisionBackboneConfig(
        model_name=args.vit_model,
        pretrained=args.vit_pretrained,
        trainable=args.vit_trainable,
        weights_path=str(args.vit_weights) if args.vit_weights else None,
    )
    image_encoder, image_projector = build_image_backbone(model.config.hidden_size, device, vit_cfg)

    if args.resume_lora is not None:
        if not args.resume_lora.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {args.resume_lora}")
        print(f"[INFO] Resuming from {args.resume_lora}")
        resume_state = torch.load(args.resume_lora, map_location="cpu")
        resume_lora_cfg = LoRAConfig(**resume_state["lora_config"])
        if resume_lora_cfg.rank != lora_cfg.rank:
            raise ValueError(
                f"Resume LoRA rank {resume_lora_cfg.rank} != current rank {lora_cfg.rank}. "
                "Please rerun with matching --lora_rank."
            )
        apply_lora(model, lora_cfg)
        lora_payload = load_packed_state(resume_state.get("lora_state_dict"))
        if lora_payload is None:
            raise RuntimeError("Resume checkpoint missing LoRA weights.")
        load_compressed_state(model, lora_payload)
        projector_state = load_packed_state(resume_state.get("image_projector"))
        if projector_state is not None:
            load_module_state(image_projector, projector_state)
        encoder_state = load_packed_state(resume_state.get("image_encoder"))
        if encoder_state is not None and vit_cfg.trainable:
            load_module_state(image_encoder, encoder_state)
        metadata = resume_state.get("metadata", {})
        if metadata:
            print(f"[INFO] Resume checkpoint metadata: {json.dumps(metadata)}")

    lora_params = count_trainable_parameters(model)
    encoder_params = count_trainable_parameters(image_encoder)
    projector_params = count_trainable_parameters(image_projector)
    total_trainable = lora_params + encoder_params + projector_params
    print(
        "Trainable parameters -> "
        f"LoRA: {lora_params:,} | ViT: {encoder_params:,} | projector: {projector_params:,} | total: {total_trainable:,}"
    )

    pad_token_id = model.embed_tokens.padding_idx

    decoder_params = [p for p in model.parameters() if p.requires_grad]
    encoder_param_list = list(image_encoder.parameters()) if vit_cfg.trainable else []
    projector_param_list = list(image_projector.parameters())
    param_groups = []
    if decoder_params:
        param_groups.append({"params": decoder_params, "lr": args.lr_lora})
    if projector_param_list:
        param_groups.append({"params": projector_param_list, "lr": args.lr_projector})
    if encoder_param_list:
        param_groups.append({"params": encoder_param_list, "lr": args.lr_vit})
    if not param_groups:
        raise RuntimeError("No trainable parameters found.")
    optimizer = AdamW(param_groups, weight_decay=args.weight_decay)
    for group in optimizer.param_groups:
        group.setdefault("initial_lr", group["lr"])
    trainable_params = decoder_params + encoder_param_list + projector_param_list

    accum_steps = max(1, args.grad_accum_steps)
    steps_per_epoch = math.ceil(len(loaders["train"]) / accum_steps)
    total_steps = max(1, args.epochs * steps_per_epoch)
    if args.warmup_steps is not None:
        warmup_steps = max(1, args.warmup_steps)
    else:
        warmup_steps = max(1, int(total_steps * args.warmup_ratio))
    warmup_steps = min(warmup_steps, total_steps)
    cosine_span = max(1, total_steps - warmup_steps)
    scheduler = CosineAnnealingLR(optimizer, T_max=cosine_span) if cosine_span > 0 else None

    best_val_loss = float("inf")
    best_path = None
    global_step = 0
    amp_enabled = args.use_amp and device.type == "cuda"
    scaler = GradScaler(enabled=amp_enabled)

    for epoch in range(1, args.epochs + 1):
        model.train()
        if vit_cfg.trainable:
            image_encoder.train()
        else:
            image_encoder.eval()
        image_projector.train()
        running_loss = 0.0

        optimizer.zero_grad()
        for step, batch in enumerate(tqdm(loaders["train"], desc=f"Epoch {epoch} [train]")):
            batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
            if "pixel_values" not in batch:
                raise ValueError("pixel_values missing from batch; ensure images_root is set correctly.")

            pixel_values = batch["pixel_values"]
            if vit_cfg.trainable:
                image_features = image_encoder(pixel_values)
            else:
                with torch.no_grad():
                    image_features = image_encoder(pixel_values)
            image_embeds = image_projector(image_features)

            token_embeds = stitch_embeddings(model, batch["input_ids"], image_embeds, args.image_token_count)
            attn_mask = build_attention_mask(batch["attention_mask"])
            attn_bias = build_attention_bias(
                seq_len=token_embeds.size(1),
                batch_size=token_embeds.size(0),
                image_token_count=args.image_token_count,
                beta=args.visual_bias_beta,
                device=device,
                dtype=token_embeds.dtype,
            )

            clip_features = None
            if use_clip_loss and clip_model is not None and "clip_pixel_values" in batch:
                clip_inputs = batch["clip_pixel_values"].to(clip_device)
                with torch.no_grad():
                    clip_encoded = clip_model.encode_image(clip_inputs)
                    clip_encoded = F.normalize(clip_encoded.float(), dim=-1, eps=1e-6)
                clip_features = clip_encoded.to(device)

            if device.type == "cuda":
                amp_context = autocast(enabled=amp_enabled)
            else:
                amp_context = nullcontext()

            with amp_context:
                outputs = model(
                    inputs_embeds=token_embeds,
                    attention_mask=attn_mask,
                    attention_bias=attn_bias,
                    return_hidden_states=use_clip_loss,
                )
                if use_clip_loss:
                    logits, hidden_states = outputs
                else:
                    logits = outputs
                    hidden_states = None
                ce_loss = compute_loss(
                    logits,
                    batch["labels"],
                    pad_token_id,
                    label_smoothing=args.label_smoothing,
                )
                clip_loss = logits.new_zeros(())
                if clip_features is not None and hidden_states is not None:
                    text_repr = pooled_text_representation(hidden_states, batch["attention_mask"], args.image_token_count)
                    clip_dim = clip_features.size(-1)
                    text_repr = text_repr[:, :clip_dim].to(torch.float32)
                    text_repr = F.normalize(text_repr, dim=-1, eps=1e-6)
                    clip_loss = clip_contrastive_loss(text_repr, clip_features, clip_logit_scale)
                loss = ce_loss + args.clip_loss_weight * clip_loss
            scaled_loss = loss / accum_steps

            if amp_enabled:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            if (step + 1) % accum_steps == 0 or (step + 1) == len(loaders["train"]):
                if amp_enabled:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
                if amp_enabled:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step <= warmup_steps:
                    warmup_ratio = global_step / max(1, warmup_steps)
                    for param_group in optimizer.param_groups:
                        param_group["lr"] = param_group["initial_lr"] * warmup_ratio
                else:
                    if scheduler is not None:
                        scheduler.step()

            running_loss += ce_loss.item()

        train_loss = running_loss / len(loaders["train"])

        model.eval()
        image_encoder.eval()
        image_projector.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in tqdm(loaders["val"], desc=f"Epoch {epoch} [val]"):
                batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
                if "pixel_values" not in batch:
                    raise ValueError("pixel_values missing from batch; ensure images_root is set correctly.")

                image_features = image_encoder(batch["pixel_values"])
                image_embeds = image_projector(image_features)

                token_embeds = stitch_embeddings(model, batch["input_ids"], image_embeds, args.image_token_count)
                attn_mask = build_attention_mask(batch["attention_mask"])
                attn_bias = build_attention_bias(
                    seq_len=token_embeds.size(1),
                    batch_size=token_embeds.size(0),
                    image_token_count=args.image_token_count,
                    beta=args.visual_bias_beta,
                    device=device,
                    dtype=token_embeds.dtype,
                )
                logits = model(inputs_embeds=token_embeds, attention_mask=attn_mask, attention_bias=attn_bias)
                loss = compute_loss(
                    logits,
                    batch["labels"],
                    pad_token_id,
                    label_smoothing=args.label_smoothing,
                )
                val_loss += loss.item()
        val_loss /= len(loaders["val"])

        print(f"Epoch {epoch}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}")
        print("Total params:", total_trainable_parameters(model, image_encoder if vit_cfg.trainable else None, image_projector))

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_path = args.output_dir / "best_lora.pt"
            save_checkpoint(
                model,
                lora_cfg,
                vit_cfg,
                image_encoder,
                image_projector,
                best_path,
                metadata={
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "image_token_count": args.image_token_count,
                    "visual_bias_beta": args.visual_bias_beta,
                },
            )

        save_checkpoint(
            model,
            lora_cfg,
            vit_cfg,
            image_encoder,
            image_projector,
            args.output_dir / f"lora_epoch{epoch}.pt",
            metadata={
                "epoch": epoch,
                "val_loss": val_loss,
                "train_loss": train_loss,
                "image_token_count": args.image_token_count,
                "visual_bias_beta": args.visual_bias_beta,
            },
        )

    if best_path is not None:
        print(f"Best checkpoint saved to {best_path} with val_loss={best_val_loss:.4f}")


def save_checkpoint(
    model: Decoder,
    lora_cfg: LoRAConfig,
    vit_cfg: VisionBackboneConfig,
    image_encoder: nn.Module,
    image_projector: nn.Module,
    path: Path,
    metadata: Dict,
) -> None:
    def _to_half_cpu(state_dict):
        if state_dict is None:
            return None
        return {k: v.detach().to(dtype=torch.float16).cpu() for k, v in state_dict.items()}

    def _quantize_state_dict(state_dict):
        if state_dict is None:
            return None
        packed = {}
        for key, tensor in state_dict.items():
            base = tensor.detach().to(torch.float32).cpu()
            max_val = float(base.abs().max())
            scale = 1.0 if max_val == 0.0 else max_val / 127.0
            quantized = torch.clamp((base / scale).round(), -128, 127).to(torch.int8).numpy()
            packed[key] = {
                "scale": scale,
                "shape": list(base.shape),
                "data": quantized.tobytes(),
            }
        return {
            "quantized": True,
            "dtype": "float16",
            "tensors": packed,
        }

    def _compress_state_dict(state_dict):
        if state_dict is None:
            return None
        buffer = io.BytesIO()
        torch.save(state_dict, buffer, _use_new_zipfile_serialization=False)
        return gzip.compress(buffer.getvalue(), compresslevel=9)

    encoder_state = (
        _compress_state_dict(_quantize_state_dict(_to_half_cpu(image_encoder.state_dict())))
        if vit_cfg.trainable
        else None
    )
    lora_state = _compress_state_dict(_quantize_state_dict(lora_state_dict(model)))
    projector_state = _compress_state_dict(_quantize_state_dict(_to_half_cpu(image_projector.state_dict())))

    state = {
        "lora_state_dict": lora_state,
        "lora_config": asdict(lora_cfg),
        "vit_config": asdict(vit_cfg),
        "image_encoder": encoder_state,
        "image_projector": projector_state,
        "metadata": metadata,
    }
    torch.save(state, path)


if __name__ == "__main__":
    main()
