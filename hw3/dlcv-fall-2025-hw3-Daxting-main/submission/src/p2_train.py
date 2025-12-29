import argparse
import json
import math
import random
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

try:
    from decoder import Config as DecoderConfig, Decoder
    from tokenization_qwen3 import Qwen3Tokenizer
except ImportError:  # pragma: no cover
    from .decoder import Config as DecoderConfig, Decoder  # type: ignore
    from .tokenization_qwen3 import Qwen3Tokenizer  # type: ignore


CURRENT_DIR = Path(__file__).resolve().parent
VOCAB_PATH = CURRENT_DIR / "vocab.json"
MERGE_PATH = CURRENT_DIR / "merges.txt"

DEFAULT_MIXED_PRECISION = "none"


def set_reproducibility(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ImageTextDataset(Dataset):
    def __init__(
        self,
        annotation_file: str,
        image_root: str,
        max_length: int,
        tokenizer: Optional[Qwen3Tokenizer] = None,
        random_caption: bool = True,
        transform: Optional[transforms.Compose] = None,
    ) -> None:
        super().__init__()
        self.annotation_file = annotation_file
        self.image_root = Path(image_root)
        self.max_length = max_length
        self.random_caption = random_caption

        if tokenizer is None:
            tokenizer = Qwen3Tokenizer(str(VOCAB_PATH), str(MERGE_PATH))
        self.tokenizer = tokenizer

        self.transform = transform or transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
            ]
        )

        with open(annotation_file, "r", encoding="utf-8") as reader:
            data = json.load(reader)

        id_to_path = {item["id"]: item["file_name"] for item in data["images"]}
        if random_caption:
            grouped: Dict[int, List[str]] = {}
            for entry in data["annotations"]:
                grouped.setdefault(entry["image_id"], []).append(entry["caption"])
            self.entries: List[Tuple[str, Sequence[str]]] = [
                (id_to_path[key], grouped[key]) for key in id_to_path if grouped.get(key)
            ]
        else:
            temp: List[Tuple[str, Sequence[str]]] = []
            for entry in data["annotations"]:
                filename = id_to_path.get(entry["image_id"])
                if filename is None:
                    continue
                temp.append((filename, [entry["caption"]]))
            self.entries = temp

        if not self.entries:
            raise ValueError("No samples available for dataset construction.")

        self.start_token = self.tokenizer.encode("<|im_start|>")[0]
        self.end_token = self.tokenizer.encode("<|im_end|>")[0]
        self.pad_token = self.tokenizer.encode("<|endoftext|>")[0]
        self._rng = random.Random()

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> Dict[str, object]:
        filename, captions = self.entries[index]
        if self.random_caption and len(captions) > 1:
            caption = self._rng.choice(list(captions))
        else:
            caption = captions[0]

        image_path = self.image_root / filename
        with Image.open(image_path).convert("RGB") as img:
            pixel_values = self.transform(img)

        input_ids, attention_mask, labels = self._encode_caption(caption)

        return {
            "pixel_values": pixel_values,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "image_id": filename,
            "caption": caption,
        }

    def _encode_caption(self, text: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tokens = self.tokenizer.encode(text)
        sequence = [self.start_token] + tokens
        if len(sequence) >= self.max_length:
            sequence = sequence[: self.max_length - 1]
        sequence.append(self.end_token)
        if len(sequence) > self.max_length:
            sequence = sequence[: self.max_length]

        length = len(sequence)
        input_ids = torch.full((self.max_length,), self.pad_token, dtype=torch.long)
        attention_mask = torch.zeros((self.max_length,), dtype=torch.long)
        labels = torch.full((self.max_length,), -100, dtype=torch.long)

        input_ids[:length] = torch.tensor(sequence, dtype=torch.long)
        attention_mask[:length] = 1
        labels[:length] = input_ids[:length]

        return input_ids, attention_mask, labels


class AdapterSpec:
    __slots__ = ("rank", "alpha", "dropout", "targets")

    def __init__(
        self,
        rank: int = 8,
        alpha: int = 16,
        dropout: float = 0.0,
        targets: Optional[Sequence[str]] = None,
    ) -> None:
        self.rank = int(rank)
        self.alpha = int(alpha)
        self.dropout = float(dropout)
        default_targets = (
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        )
        self.targets = set(targets or default_targets)


class LowRankLinear(nn.Module):
    def __init__(self, base: nn.Linear, spec: AdapterSpec) -> None:
        super().__init__()
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = max(spec.rank, 0)
        self.scale = (spec.alpha / spec.rank) if spec.rank > 0 else 0.0

        self.base_weight = nn.Parameter(base.weight.detach().clone(), requires_grad=False)
        if base.bias is not None:
            self.base_bias = nn.Parameter(base.bias.detach().clone(), requires_grad=False)
        else:
            self.register_parameter("base_bias", None)

        if self.rank > 0:
            self.adapter_in = nn.Parameter(torch.zeros(self.in_features, self.rank))
            self.adapter_out = nn.Parameter(torch.zeros(self.rank, self.out_features))
            nn.init.kaiming_uniform_(self.adapter_in, a=math.sqrt(5))
            nn.init.zeros_(self.adapter_out)
            self.drop = nn.Dropout(spec.dropout) if spec.dropout > 0.0 else nn.Identity()
        else:
            self.register_parameter("adapter_in", None)
            self.register_parameter("adapter_out", None)
            self.drop = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        result = F.linear(x, self.base_weight, self.base_bias)
        if self.rank == 0:
            return result
        update = torch.matmul(self.drop(x), self.adapter_in)
        update = torch.matmul(update, self.adapter_out)
        return result + self.scale * update

    @property
    def adaptive_parameters(self) -> Iterable[nn.Parameter]:
        if self.rank == 0:
            return []
        return [self.adapter_in, self.adapter_out]


def swap_linear_layers(module: nn.Module, spec: AdapterSpec) -> List[str]:
    replaced: List[str] = []
    for name, child in list(module.named_modules()):
        if not isinstance(child, nn.Linear):
            continue
        leaf = name.split(".")[-1]
        if leaf not in spec.targets:
            continue
        parent = module
        if "." in name:
            parts = name.split(".")
            for segment in parts[:-1]:
                parent = getattr(parent, segment)
            attribute = parts[-1]
        else:
            attribute = name
        adapted = LowRankLinear(child, spec)
        setattr(parent, attribute, adapted)
        replaced.append(name)
    return replaced


def enable_adapters_only(module: nn.Module) -> None:
    for parameter in module.parameters():
        parameter.requires_grad = False
    for child in module.modules():
        if isinstance(child, LowRankLinear) and child.rank > 0:
            for param in child.adaptive_parameters:
                param.requires_grad = True


def collect_adapter_state(module: nn.Module) -> Dict[str, torch.Tensor]:
    payload: Dict[str, torch.Tensor] = {}
    for name, child in module.named_modules():
        if isinstance(child, LowRankLinear) and child.rank > 0:
            payload[f"{name}.adapter_in"] = child.adapter_in.detach().cpu()
            payload[f"{name}.adapter_out"] = child.adapter_out.detach().cpu()
    return payload


class ProjectionHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, depth: int, dropout: float) -> None:
        super().__init__()
        depth = max(depth, 1)
        dims = [input_dim] + [hidden_dim] * (depth - 1) + [output_dim]
        self.layers = nn.ModuleList(nn.Linear(dims[idx], dims[idx + 1]) for idx in range(len(dims) - 1))
        self.dropout = float(dropout)
        self.norm = nn.LayerNorm(output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        h = x
        last_index = len(self.layers) - 1
        for idx, layer in enumerate(self.layers):
            h = layer(h)
            if idx != last_index:
                h = F.gelu(h)
                if self.dropout > 0.0:
                    h = F.dropout(h, p=self.dropout, training=self.training)
        return self.norm(h)


class ModelConfig:
    def __init__(self) -> None:
        self.vision_encoder = "vit_large_patch14_clip_224.openai"
        self.vision_pretrained = True
        self.drop_cls_token = True
        self.train_vision = False
        self.connector_hidden_dim = 1024
        self.connector_depth = 2
        self.connector_dropout = 0.1
        self.decoder_checkpoint = "hw3_data/p2_data/decoder_model.bin"
        self.adapter = AdapterSpec()


class CaptionNetwork(nn.Module):
    def __init__(self, cfg: ModelConfig, tokenizer: Optional[Qwen3Tokenizer] = None) -> None:
        super().__init__()
        self.cfg = cfg
        if tokenizer is None:
            tokenizer = Qwen3Tokenizer(str(VOCAB_PATH), str(MERGE_PATH))
        self.tokenizer = tokenizer

        self.vision_encoder = timm.create_model(
            cfg.vision_encoder,
            pretrained=cfg.vision_pretrained,
            num_classes=0,
            global_pool="",
        )
        vision_dim = self._discover_width(self.vision_encoder)

        decoder_cfg = DecoderConfig()
        self.decoder = Decoder(decoder_cfg)
        self.decoder.load_state_dict(torch.load(cfg.decoder_checkpoint, map_location="cpu"), strict=False)

        self.bridge = ProjectionHead(
            input_dim=vision_dim,
            hidden_dim=cfg.connector_hidden_dim,
            output_dim=decoder_cfg.hidden_size,
            depth=cfg.connector_depth,
            dropout=cfg.connector_dropout,
        )

        swap_linear_layers(self.decoder, cfg.adapter)
        enable_adapters_only(self.decoder)

        if not cfg.train_vision:
            for param in self.vision_encoder.parameters():
                param.requires_grad = False

    def _discover_width(self, module: nn.Module) -> int:
        if hasattr(module, "embed_dim"):
            return int(getattr(module, "embed_dim"))
        if hasattr(module, "num_features"):
            return int(getattr(module, "num_features"))
        raise ValueError("Unable to determine vision encoder hidden dimension.")

    @torch.no_grad()
    def encode_images(self, pixel_values: torch.Tensor) -> torch.Tensor:
        features = self.vision_encoder.forward_features(pixel_values)
        if isinstance(features, dict):
            if "x" in features:
                features = features["x"]
            elif "last_hidden_state" in features:
                features = features["last_hidden_state"]
        if isinstance(features, (tuple, list)):
            features = features[0]
        if features.ndim == 2:
            features = features.unsqueeze(1)
        if self.cfg.drop_cls_token and features.size(1) > 1:
            features = features[:, 1:, :]
        return features

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        vision_tokens = self.bridge(self.encode_images(pixel_values))
        text_embeds = self.decoder.embed_tokens(input_ids)
        dtype = self.decoder.embed_tokens.weight.dtype
        vision_tokens = vision_tokens.to(dtype)
        text_embeds = text_embeds.to(dtype)

        inputs_embeds = torch.cat([vision_tokens, text_embeds], dim=1)

        if attention_mask is not None:
            prefix = torch.ones(
                (attention_mask.size(0), vision_tokens.size(1)),
                dtype=attention_mask.dtype,
                device=attention_mask.device,
            )
            attention_mask = torch.cat([prefix, attention_mask], dim=1)

        if labels is not None:
            ignore = torch.full(
                (labels.size(0), vision_tokens.size(1)),
                -100,
                dtype=labels.dtype,
                device=labels.device,
            )
            labels = torch.cat([ignore, labels], dim=1)

        logits = self.decoder(inputs_embeds=inputs_embeds)
        loss = None
        if labels is not None:
            shifted_logits = logits[:, :-1, :].contiguous()
            shifted_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shifted_logits.view(-1, shifted_logits.size(-1)),
                shifted_labels.view(-1),
                ignore_index=-100,
            )

        return {"loss": loss, "logits": logits, "attention_mask": attention_mask}

    @staticmethod
    def _apply_penalty(logits: torch.Tensor, history: torch.Tensor, penalty: float) -> None:
        if penalty == 1.0:
            return
        penalty = max(penalty, 1e-6)
        for idx in range(logits.size(0)):
            tokens = torch.unique(history[idx])
            if tokens.numel() == 0:
                continue
            selection = logits[idx, tokens]
            positive = selection >= 0
            selection[positive] /= penalty
            selection[~positive] *= penalty
            logits[idx, tokens] = selection

    @staticmethod
    def _block_repeated(history: torch.Tensor, n: int) -> List[set]:
        if n <= 0:
            return [set() for _ in range(history.size(0))]
        prefix = n - 1
        blocked: List[set] = []
        for sentence in history.tolist():
            if len(sentence) < n:
                blocked.append(set())
                continue
            store: Dict[Tuple[int, ...], set] = {}
            for idx in range(len(sentence) - n + 1):
                chunk = sentence[idx : idx + n]
                key = tuple(chunk[:prefix])
                store.setdefault(key, set()).add(chunk[-1])
            current_key = tuple(sentence[-prefix:]) if prefix > 0 else tuple()
            blocked.append(store.get(current_key, set()))
        return blocked

    @torch.no_grad()
    def generate(
        self,
        pixel_values: torch.Tensor,
        max_new_tokens: int = 32,
        eos_token_id: Optional[int] = None,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 0.0,
        repetition_penalty: float = 1.0,
        no_repeat_ngram_size: int = 0,
    ) -> torch.Tensor:
        self.eval()
        device = pixel_values.device
        start_token = self.tokenizer.encode("<|im_start|>")[0]
        eos_id = eos_token_id or self.tokenizer.encode("<|im_end|>")[0]

        vision_tokens = self.bridge(self.encode_images(pixel_values)).to(self.decoder.embed_tokens.weight.dtype)
        result = torch.full((pixel_values.size(0), 1), start_token, dtype=torch.long, device=device)
        collected: List[torch.Tensor] = []

        temp = max(temperature, 1e-5)
        top_k = max(int(top_k), 0)
        top_p = float(top_p)
        ngram = int(no_repeat_ngram_size)

        for _ in range(max_new_tokens):
            text_embeds = self.decoder.embed_tokens(result).to(vision_tokens.dtype)
            decoder_inp = torch.cat([vision_tokens, text_embeds], dim=1)
            logits = self.decoder(inputs_embeds=decoder_inp)
            next_logits = logits[:, -1, :]

            self._apply_penalty(next_logits, result, repetition_penalty)

            if ngram > 0:
                blocked = self._block_repeated(result, ngram)
                for idx, banned in enumerate(blocked):
                    if banned:
                        next_logits[idx, list(banned)] = -float("inf")

            next_logits = next_logits / temp

            if top_k > 0:
                values, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)), dim=-1)
                threshold = values[:, -1].unsqueeze(-1)
                next_logits = next_logits.masked_fill(next_logits < threshold, -float("inf"))

            if 0.0 < top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(next_logits, descending=True, dim=-1)
                probs = torch.softmax(sorted_logits, dim=-1)
                cumulative = probs.cumsum(dim=-1)
                mask = cumulative > top_p
                mask[:, 1:] = mask[:, :-1].clone()
                mask[:, 0] = False
                for idx in range(next_logits.size(0)):
                    next_logits[idx, sorted_indices[idx, mask[idx]]] = -float("inf")

            if top_k > 0 or (0.0 < top_p < 1.0) or temp != 1.0:
                probs = torch.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)

            result = torch.cat([result, next_token], dim=1)
            collected.append(next_token)

            if torch.all(next_token.squeeze(-1) == eos_id):
                break

        if not collected:
            return result
        return torch.cat([result[:, :1], torch.cat(collected, dim=1)], dim=1)


class Trainer:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
        self.tokenizer = Qwen3Tokenizer(str(VOCAB_PATH), str(MERGE_PATH))
        self.model: Optional[CaptionNetwork] = None
        self.mixed_precision = DEFAULT_MIXED_PRECISION

    @staticmethod
    def _collate(batch: List[Dict[str, object]]) -> Dict[str, object]:
        pixel_values = torch.stack([item["pixel_values"] for item in batch])
        input_ids = torch.stack([item["input_ids"] for item in batch])
        attention_mask = torch.stack([item["attention_mask"] for item in batch])
        labels = torch.stack([item["labels"] for item in batch])
        return {
            "pixel_values": pixel_values,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "image_id": [item["image_id"] for item in batch],
            "caption": [item["caption"] for item in batch],
        }

    def _build_loader(self, split: str) -> Optional[DataLoader]:
        if split == "val" and (not self.args.val_annotations or not self.args.val_image_root):
            return None

        if split == "train":
            annotation = self.args.train_annotations
            image_root = self.args.train_image_root
            random_caption = not self.args.deterministic_caption
            batch_size = self.args.batch_size
        else:
            annotation = self.args.val_annotations
            image_root = self.args.val_image_root
            random_caption = False
            batch_size = self.args.eval_batch_size

        dataset = ImageTextDataset(
            annotation_file=annotation,
            image_root=image_root,
            max_length=self.args.max_seq_len,
            tokenizer=self.tokenizer,
            random_caption=random_caption,
        )
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=self.args.num_workers,
            pin_memory=True,
            collate_fn=self._collate,
        )

    def _build_model(self) -> CaptionNetwork:
        cfg = ModelConfig()
        cfg.adapter = AdapterSpec(
            rank=self.args.lora_rank,
            alpha=self.args.lora_alpha,
            dropout=self.args.lora_dropout,
        )

        model = CaptionNetwork(cfg, tokenizer=self.tokenizer)
        model.to(self.device)
        return model

    def _optimizer(self) -> torch.optim.Optimizer:
        params = [p for p in self.model.parameters() if p.requires_grad]  # type: ignore[union-attr]
        if not params:
            raise ValueError("No trainable parameters found; check adapter configuration.")
        return torch.optim.AdamW(
            params,
            lr=self.args.learning_rate,
            betas=(0.9, 0.98),
            weight_decay=self.args.weight_decay,
        )

    def _scheduler(self, optimizer: torch.optim.Optimizer, steps: int):
        if self.args.warmup_steps <= 0 and self.args.max_train_steps <= 0:
            return None

        warmup = self.args.warmup_steps
        total_steps = self.args.max_train_steps if self.args.max_train_steps > 0 else steps

        def lr_lambda(step: int) -> float:
            if warmup > 0 and step < warmup:
                return float(step) / float(max(1, warmup))
            if total_steps <= warmup:
                return 1.0
            progress = (total_steps - step) / float(max(1, total_steps - warmup))
            return max(progress, 0.0)

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    def _store_checkpoint(self, step: int) -> None:
        if self.model is None or step <= 0:
            return
        output_dir = Path(self.args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        bridge_state = {
            key: value.detach().to(torch.float16).cpu() for key, value in self.model.bridge.state_dict().items()
        }
        adapter_state = {
            key: tensor.to(torch.float16).cpu() for key, tensor in collect_adapter_state(self.model.decoder).items()
        }
        torch.save(
            {"connector": bridge_state, "decoder_lora": adapter_state},
            output_dir / f"checkpoint_step_{step}.pt",
        )

    def _evaluate(self, loader: DataLoader) -> float:
        assert self.model is not None
        self.model.eval()
        cumulative_loss = 0.0
        total_samples = 0

        use_amp = self.mixed_precision != "none" and self.device.type == "cuda"
        dtype = torch.float16 if self.mixed_precision == "fp16" else torch.bfloat16

        with torch.no_grad():
            context = (
                torch.cuda.amp.autocast(dtype=dtype, enabled=True) if use_amp else nullcontext()  # type: ignore[arg-type]
            )
            with context:
                for batch in loader:
                    pixel_values = batch["pixel_values"].to(self.device, non_blocking=True)
                    input_ids = batch["input_ids"].to(self.device, non_blocking=True)
                    attention_mask = batch["attention_mask"].to(self.device, non_blocking=True)
                    labels = batch["labels"].to(self.device, non_blocking=True)

                    outputs = self.model(
                        pixel_values=pixel_values,
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                    )
                    loss = outputs["loss"]
                    batch_size = pixel_values.size(0)
                    cumulative_loss += loss.item() * batch_size
                    total_samples += batch_size

        self.model.train()
        return cumulative_loss / max(1, total_samples)

    def fit(self) -> None:
        set_reproducibility(self.args.seed)
        train_loader = self._build_loader("train")
        if train_loader is None:
            raise ValueError("Training loader could not be constructed.")
        val_loader = self._build_loader("val")

        self.model = self._build_model()
        optimizer = self._optimizer()

        steps_per_epoch = len(train_loader)
        planned_steps = self.args.epochs * steps_per_epoch
        if self.args.max_train_steps > 0:
            planned_steps = min(planned_steps, self.args.max_train_steps)
        scheduler = self._scheduler(optimizer, planned_steps)

        scaler = torch.cuda.amp.GradScaler(enabled=(self.mixed_precision == "fp16"))

        best_val: Optional[float] = None
        global_step = 0

        for epoch in range(self.args.epochs):
            progress = tqdm(
                enumerate(train_loader, start=1),
                total=len(train_loader),
                desc=f"Epoch {epoch + 1}/{self.args.epochs}",
                disable=self.args.disable_tqdm,
            )
            optimizer.zero_grad()

            for step_idx, batch in progress:
                pixel_values = batch["pixel_values"].to(self.device, non_blocking=True)
                input_ids = batch["input_ids"].to(self.device, non_blocking=True)
                attention_mask = batch["attention_mask"].to(self.device, non_blocking=True)
                labels = batch["labels"].to(self.device, non_blocking=True)

                use_amp = self.mixed_precision != "none" and self.device.type == "cuda"
                if self.mixed_precision == "bf16" and self.device.type != "cuda":
                    use_amp = False
                dtype = torch.float16 if self.mixed_precision == "fp16" else torch.bfloat16
                context = torch.cuda.amp.autocast(dtype=dtype, enabled=use_amp) if use_amp else nullcontext()

                with context:
                    outputs = self.model(
                        pixel_values=pixel_values,
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                    )
                    loss_value = outputs["loss"].detach().item()
                    loss = outputs["loss"] / self.args.gradient_accumulation_steps

                if use_amp:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                should_step = step_idx % self.args.gradient_accumulation_steps == 0
                if should_step:
                    if self.args.max_grad_norm is not None:
                        if use_amp:
                            scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.max_grad_norm)

                    if use_amp:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    optimizer.zero_grad()

                    if scheduler is not None:
                        scheduler.step()

                    global_step += 1

                    if self.args.log_every > 0 and global_step % self.args.log_every == 0:
                        progress.set_postfix({"loss": f"{loss_value:.4f}"})

                    if self.args.save_every > 0 and global_step % self.args.save_every == 0:
                        self._store_checkpoint(global_step)

                    if 0 < self.args.max_train_steps <= global_step:
                        break

            reached_limit = 0 < self.args.max_train_steps <= global_step
            if reached_limit:
                self._store_checkpoint(global_step)
                break

            if val_loader is not None:
                val_loss = self._evaluate(val_loader)
                print(f"[Validation] Epoch {epoch + 1}: loss={val_loss:.4f}")
                if best_val is None or val_loss < best_val:
                    best_val = val_loss
                    self._store_checkpoint(global_step)

            self._store_checkpoint(global_step)

        if self.args.final_checkpoint:
            self._store_checkpoint(global_step)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Problem 2 training entrypoint with LoRA adapters.")

    parser.add_argument("--train_annotations", type=str, default="hw3_data/p2_data/train.json")
    parser.add_argument("--train_image_root", type=str, default="hw3_data/p2_data/images/train")
    parser.add_argument("--val_annotations", type=str, default="", help="Path to validation annotations.")
    parser.add_argument("--val_image_root", type=str, default="", help="Path to validation images.")
    parser.add_argument("--output_dir", type=str, default="checkpoints")

    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--eval_batch_size", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--max_train_steps", type=int, default=0)
    parser.add_argument("--warmup_steps", type=int, default=0)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--save_every", type=int, default=0)
    parser.add_argument("--final_checkpoint", action="store_true")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--max_seq_len", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--disable_tqdm", action="store_true")
    parser.add_argument("--deterministic_caption", action="store_true")

    parser.add_argument("--lora_rank", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.0)

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    trainer = Trainer(args)
    trainer.fit()
