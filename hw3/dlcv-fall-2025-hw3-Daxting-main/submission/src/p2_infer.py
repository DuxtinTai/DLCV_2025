#!/usr/bin/env python3

from __future__ import annotations

import argparse
import gzip
import io
import json
import math
import random
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from torch.utils.data import DataLoader, Dataset
try:
    import clip  # type: ignore
except ImportError:  # pragma: no cover - clip is optional unless reranking
    clip = None

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from decoder import Config, Decoder
from tokenization_qwen3 import Qwen3Tokenizer
from p2_lora import LoRAConfig, apply_lora, load_lora_state_dict
from p2_multimodal import build_attention_bias, build_attention_mask, stitch_embeddings

def list_image_names_from_dir(images_root: Path) -> List[str]:
    """Return image basenames (without extension) for all .jpg files under images_root."""
    if not images_root.exists():
        raise FileNotFoundError(f"images_root not found: {images_root}")
    names = [p.stem for p in sorted(images_root.glob("*.jpg"))]
    if not names:
        raise RuntimeError(f"No .jpg images found in {images_root}. "
                           f"Either provide a valid --annotation_file or put .jpg images under images_root.")
    return names



def _dequantize_state_dict(state):
    if not isinstance(state, dict) or not state.get("quantized"):
        return state
    tensors = state.get("tensors", {})
    target_dtype = torch.float16 if state.get("dtype", "float16") == "float16" else torch.float32
    restored = {}
    for name, meta in tensors.items():
        data = np.frombuffer(meta["data"], dtype=np.int8).astype(np.float32)
        shape = tuple(meta["shape"])
        tensor = torch.from_numpy(data.reshape(shape)) * float(meta["scale"])
        restored[name] = tensor.to(dtype=target_dtype)
    return restored


def load_state_payload(payload):
    if payload is None:
        return None
    if isinstance(payload, (bytes, bytearray)):
        buffer = io.BytesIO(gzip.decompress(payload))
        state = torch.load(buffer, map_location="cpu")
        return _dequantize_state_dict(state)
    return _dequantize_state_dict(payload)

try:
    from .p2_vision import (
        DEFAULT_VIT_MODEL,
        VisionBackboneConfig,
        build_image_backbone,
        get_image_transform,
    )
except ImportError:  # pragma: no cover - fallback when running as script
    from p2_vision import DEFAULT_VIT_MODEL, VisionBackboneConfig, build_image_backbone, get_image_transform


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inference script for Problem 2")
    parser.add_argument("--annotation_file", type=Path, default=Path("hw3_data/p2_data/val.json"))
    parser.add_argument("--output_json", type=Path, default=Path("p2_pred.json"))
    parser.add_argument("--vocab", type=Path, default=Path("vocab.json"))
    parser.add_argument("--merges", type=Path, default=Path("merges.txt"))
    parser.add_argument("--base_checkpoint", type=Path, default=Path("hw3_data/p2_data/decoder_model.bin"))
    parser.add_argument("--lora_checkpoint", type=Path, required=True)
    parser.add_argument("--images_root", type=Path, default=Path("hw3_data/p2_data/images/val"))
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=0)
    parser.add_argument("--beam_size", type=int, default=2)
    parser.add_argument("--length_penalty", type=float, default=1.05)
    parser.add_argument("--repetition_penalty", type=float, default=1.12)
    parser.add_argument("--no_repeat_ngram_size", type=int, default=3)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--loader_workers", type=int, default=2)
    parser.add_argument("--prefetch_factor", type=int, default=2)
    parser.add_argument("--image_token_count", type=int, default=None, help="Override image token prefix. Defaults to checkpoint metadata or 4.")
    parser.add_argument("--visual_bias_beta", type=float, default=None, help="Override attention bias beta.")
    parser.add_argument("--vit_model", type=str, default=DEFAULT_VIT_MODEL)
    vit_pretrained = parser.add_mutually_exclusive_group()
    vit_pretrained.add_argument("--vit_pretrained", dest="vit_pretrained", action="store_true")
    vit_pretrained.add_argument("--vit_random_init", dest="vit_pretrained", action="store_false")
    parser.set_defaults(vit_pretrained=True)
    parser.add_argument("--vit_weights", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--retry_fraction", type=float, default=0.0, help="Fraction of samples to retry with a larger beam.")
    parser.add_argument("--retry_beam_size", type=int, default=3, help="Beam size to use for retries.")
    parser.add_argument("--retry_max_new_tokens", type=int, default=96, help="Max new tokens for retry decoding.")
    parser.add_argument("--beam_candidates", type=int, default=2, help="Number of beam hypotheses to keep for reranking.")
    rerank_group = parser.add_mutually_exclusive_group()
    rerank_group.add_argument("--clip_rerank", dest="clip_rerank", action="store_true")
    rerank_group.add_argument("--no_clip_rerank", dest="clip_rerank", action="store_false")
    parser.set_defaults(clip_rerank=True)
    parser.add_argument("--clip_weight", type=float, default=0.33, help="Relative weight for CLIP scores during reranking.")
    parser.add_argument("--logprob_weight", type=float, default=1.0, help="Relative weight for language model log-prob during reranking.")
    parser.add_argument("--clip_device", type=str, default=None, help="Device for running the CLIP reranker. Defaults to CUDA if available.")
    parser.add_argument("--no_kv_cache", dest="use_kv_cache", action="store_false", help="Disable KV cache even during greedy decoding.")
    parser.set_defaults(use_kv_cache=True)
    parser.add_argument("--keyword_source", type=Path, default=Path("hw3_data/p2_data/train.json"))
    parser.add_argument("--keyword_limit", type=int, default=256)
    parser.add_argument("--keyword_topk", type=int, default=3)
    parser.add_argument("--keyword_bias", type=float, default=0.4)
    parser.add_argument("--deterministic", dest="deterministic", action="store_true", help="Force deterministic kernels for reproducibility.")
    parser.add_argument(
        "--non_deterministic",
        dest="deterministic",
        action="store_false",
        help="Allow fastest kernels even if results vary slightly between runs.",
    )
    parser.set_defaults(deterministic=True)
    return parser.parse_args()


def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    try:
        if deterministic:
            torch.use_deterministic_algorithms(True, warn_only=True)
        else:
            torch.use_deterministic_algorithms(False)
    except Exception:
        pass
    if not deterministic:
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass


def resolve_device(requested: str | None) -> torch.device:
    if requested is None or requested.lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    requested = requested.lower()
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print("[WARN] CUDA requested but not available; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(requested)


def build_model(base_checkpoint: Path, lora_ckpt: Path, device: torch.device):
    model = Decoder(Config())
    try:
        state_dict = torch.load(base_checkpoint, map_location="cpu", weights_only=True)
    except (TypeError, RuntimeError):
        state_dict = torch.load(base_checkpoint, map_location="cpu")
    model.load_state_dict(state_dict, strict=False)
    for param in model.parameters():
        param.requires_grad_(False)

    ckpt = torch.load(lora_ckpt, map_location="cpu")
    lora_cfg = LoRAConfig(**ckpt["lora_config"])
    apply_lora(model, lora_cfg)
    lora_state = load_state_payload(ckpt.get("lora_state_dict"))
    if lora_state is None:
        raise RuntimeError("Checkpoint missing LoRA state.")
    load_lora_state_dict(model, lora_state, strict=False)
    model.to(device)
    model.eval()
    return model, ckpt


def load_annotation(annotation_file: Path) -> List[str]:
    with annotation_file.open("r", encoding="utf-8") as f:
        annotations = json.load(f)
    return [img["file_name"].replace(".jpg", "") for img in annotations["images"]]


def decode_tokens(tokenizer: Qwen3Tokenizer, token_ids: List[int]) -> str:
    pad_id = tokenizer.encoder[tokenizer.pad_token]
    bos_id = tokenizer.encoder["<|im_start|>"]
    eos_id = tokenizer.encoder["<|im_end|>"]

    filtered = []
    for tid in token_ids:
        if tid in {pad_id, bos_id}:
            continue
        if tid == eos_id:
            break
        filtered.append(tid)
    return tokenizer.decode(filtered).strip()


def load_keyword_candidates(source: Path, limit: int = 256) -> List[str]:
    if source is None or not source.exists():
        return []
    with source.open("r", encoding="utf-8") as f:
        data = json.load(f)
    candidates: List[str] = []
    if isinstance(data, dict):
        for entry in data.get("categories", []):
            name = entry.get("name")
            if name:
                candidates.append(name.lower())
    if not candidates and isinstance(data, dict):
        counter: Counter[str] = Counter()
        for ann in data.get("annotations", []):
            caption = ann.get("caption", "")
            for token in re.findall(r"[a-zA-Z][a-zA-Z\-]*", caption.lower()):
                word = token.strip("-")
                if len(word) >= 3:
                    counter[word] += 1
        candidates = [word for word, _ in counter.most_common(limit * 2)]
    cleaned: List[str] = []
    seen = set()
    for word in candidates:
        word = word.strip()
        if not word or word in seen:
            continue
        seen.add(word)
        cleaned.append(word)
        if len(cleaned) >= limit:
            break
    return cleaned


def keyword_ids_from_strings(keywords: List[str], tokenizer: Qwen3Tokenizer) -> List[int]:
    token_ids: List[int] = []
    seen = set()
    for word in keywords:
        encoded = tokenizer.encode(word)
        if not encoded:
            continue
        token_id = encoded[0]
        if token_id in seen:
            continue
        seen.add(token_id)
        token_ids.append(token_id)
    return token_ids


def apply_keyword_bias(logits: torch.Tensor, keyword_ids: Optional[torch.Tensor], bias: float) -> torch.Tensor:
    if keyword_ids is None or bias <= 0 or keyword_ids.numel() == 0:
        return logits
    logits[..., keyword_ids] += bias
    return logits


def mask_repeated_ngrams(logits: torch.Tensor, sequence: torch.Tensor, n: int) -> torch.Tensor:
    if n <= 0 or sequence.size(1) < n:
        return logits
    generated = sequence[0].tolist()
    prefix = generated[-(n - 1):] if n > 1 else []
    banned = []
    for i in range(len(generated) - n + 1):
        ngram = generated[i : i + n]
        if n == 1 or ngram[:-1] == prefix:
            banned.append(ngram[-1])
    if banned:
        logits[..., banned] = float("-inf")
    return logits


def build_initial_sequence(tokenizer: Qwen3Tokenizer, image_token_count: int, device: torch.device) -> torch.Tensor:
    pad_id = tokenizer.encoder[tokenizer.pad_token]
    bos_id = tokenizer.encoder["<|im_start|>"]
    prefix = [pad_id] * max(0, image_token_count) + [bos_id]
    return torch.tensor([prefix], device=device, dtype=torch.long)


def initial_decoder_pass(
    model: Decoder,
    input_ids: torch.Tensor,
    image_embed: torch.Tensor,
    attention_mask: torch.Tensor,
    image_token_count: int,
    visual_bias_beta: float,
) -> Tuple[torch.Tensor, Tuple[Tuple[torch.Tensor, torch.Tensor], ...]]:
    token_embeds = stitch_embeddings(model, input_ids, image_embed, image_token_count)
    attn_mask = build_attention_mask(attention_mask)
    attn_bias = build_attention_bias(
        seq_len=token_embeds.size(1),
        batch_size=token_embeds.size(0),
        image_token_count=image_token_count,
        beta=visual_bias_beta,
        device=token_embeds.device,
        dtype=token_embeds.dtype,
    )
    outputs = model(
        inputs_embeds=token_embeds,
        attention_mask=attn_mask,
        attention_bias=attn_bias,
        use_cache=True,
    )
    logits, past_key_values = outputs[:2]
    return logits[:, -1, :], past_key_values


def decoder_step_with_cache(
    model: Decoder,
    next_token: torch.Tensor,
    attention_mask: torch.Tensor,
    past_key_values: Tuple[Tuple[torch.Tensor, torch.Tensor], ...],
    image_token_count: int,
    visual_bias_beta: float,
) -> Tuple[torch.Tensor, Tuple[Tuple[torch.Tensor, torch.Tensor], ...]]:
    past_length = past_key_values[0][0].size(2)
    attn_mask = build_attention_mask(attention_mask, past_length)
    dtype = model.embed_tokens.weight.dtype
    attn_bias = build_attention_bias(
        seq_len=attention_mask.size(1),
        batch_size=attention_mask.size(0),
        image_token_count=image_token_count,
        beta=visual_bias_beta,
        device=attention_mask.device,
        dtype=dtype,
        query_len=next_token.size(1),
    )
    position_ids = torch.arange(
        past_length,
        past_length + next_token.size(1),
        dtype=torch.long,
        device=next_token.device,
    ).unsqueeze(0)
    outputs = model(
        input_ids=next_token,
        attention_mask=attn_mask,
        attention_bias=attn_bias,
        past_key_values=past_key_values,
        use_cache=True,
        position_ids=position_ids,
    )
    logits, past_key_values = outputs[:2]
    return logits[:, -1, :], past_key_values


def advance_beam_state(
    model: Decoder,
    state: BeamState,
    token_id: torch.Tensor,
    log_prob: float,
    image_token_count: int,
    visual_bias_beta: float,
    eos_id: int,
) -> BeamState:
    device = state.tokens.device
    token_tensor = token_id.view(1, 1).to(device)
    new_tokens = torch.cat([state.tokens, token_tensor], dim=-1)
    new_attention_mask = torch.cat(
        [state.attention_mask, torch.ones((state.attention_mask.size(0), 1), dtype=state.attention_mask.dtype, device=device)],
        dim=-1,
    )
    logits, next_kv = decoder_step_with_cache(
        model,
        token_tensor,
        new_attention_mask,
        state.past_key_values,
        image_token_count,
        visual_bias_beta,
    )
    new_logits = logits
    finished = token_id.item() == eos_id
    return BeamState(
        tokens=new_tokens,
        score=state.score + log_prob,
        finished=finished,
        past_key_values=next_kv,
        attention_mask=new_attention_mask,
        logits=new_logits,
    )


@dataclass
class CaptionOutput:
    caption: str
    total_log_prob: float
    length: int
    clip_score: Optional[float] = None

    @property
    def avg_log_prob(self) -> float:
        if self.length <= 0:
            return float("-inf")
        return self.total_log_prob / float(self.length)


@dataclass
class BeamState:
    tokens: torch.Tensor
    score: float
    finished: bool
    past_key_values: Tuple[Tuple[torch.Tensor, torch.Tensor], ...]
    attention_mask: torch.Tensor
    logits: torch.Tensor


class InferenceDataset(Dataset):
    def __init__(
        self,
        image_names: List[str],
        images_root: Path,
        image_transform,
        clip_transform=None,
    ) -> None:
        self.image_names = image_names
        self.images_root = images_root
        self.image_transform = image_transform
        self.clip_transform = clip_transform

    def __len__(self) -> int:
        return len(self.image_names)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor | str]:
        image_name = self.image_names[index]
        image_path = self.images_root / f"{image_name}.jpg"
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        image = Image.open(image_path).convert("RGB")
        sample: Dict[str, torch.Tensor | str] = {
            "image_name": image_name,
            "pixel_values": self.image_transform(image),
        }
        if self.clip_transform is not None:
            sample["clip_pixel_values"] = self.clip_transform(image)
        return sample


def inference_collate(batch: List[Dict[str, torch.Tensor | str]]) -> Dict[str, torch.Tensor | List[str]]:
    pixel_values = torch.stack([item["pixel_values"] for item in batch], dim=0)
    names = [item["image_name"] for item in batch]
    collated: Dict[str, torch.Tensor | List[str]] = {
        "pixel_values": pixel_values,
        "image_names": names,
    }
    if "clip_pixel_values" in batch[0]:
        clip_pixels = torch.stack([item["clip_pixel_values"] for item in batch], dim=0)
        collated["clip_pixel_values"] = clip_pixels
    return collated


class ClipReranker:
    def __init__(self, device: Optional[str] = None, scale: float = 2.5):
        if clip is None:
            raise RuntimeError("clip package not found. Install the OpenAI CLIP package before using --clip_rerank.")
        preferred = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(preferred)
        try:
            self.model, self.preprocess = clip.load("ViT-B/32", device=self.device, jit=False)
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(f"Failed to initialize CLIP model on {self.device}: {exc}") from exc
        self.model.eval()
        self.scale = scale
        self.keyword_texts: List[str] = []
        self.keyword_text_embeds: Optional[torch.Tensor] = None

    def encode_images(self, images: List[Image.Image]) -> torch.Tensor:
        if not images:
            return torch.empty(0, 512)
        batch = torch.stack([self.preprocess(img) for img in images], dim=0).to(self.device)
        with torch.no_grad():
            feats = self.model.encode_image(batch).float()
        feats = torch.nn.functional.normalize(feats, dim=-1, eps=1e-6)
        return feats.detach().cpu()

    def encode_preprocessed(self, clip_pixels: torch.Tensor) -> torch.Tensor:
        if clip_pixels.numel() == 0:
            return torch.empty(0, 512)
        batch = clip_pixels.to(self.device)
        with torch.no_grad():
            feats = self.model.encode_image(batch).float()
        feats = torch.nn.functional.normalize(feats, dim=-1, eps=1e-6)
        return feats.detach().cpu()

    def score_captions(self, image_feat: torch.Tensor, captions: List[str]) -> List[float]:
        if image_feat is None or not captions:
            return [0.0] * len(captions)
        tokens = clip.tokenize(captions, truncate=True).to(self.device)
        feat = image_feat.to(self.device)
        if feat.ndim == 1:
            feat = feat.unsqueeze(0)
        feat = torch.nn.functional.normalize(feat, dim=-1, eps=1e-6)
        with torch.no_grad():
            text_feat = self.model.encode_text(tokens).float()
            text_feat = torch.nn.functional.normalize(text_feat, dim=-1, eps=1e-6)
            scores = torch.matmul(text_feat, feat.transpose(0, 1)).squeeze(-1)
        return [max(score.item(), 0.0) * self.scale for score in scores]

    def score_caption(self, image_feat: torch.Tensor, caption: str) -> float:
        scores = self.score_captions(image_feat, [caption])
        return scores[0] if scores else 0.0

    def register_keywords(self, keywords: List[str]) -> None:
        clean = []
        seen = set()
        for word in keywords:
            word = word.strip().lower()
            if not word or word in seen:
                continue
            seen.add(word)
            clean.append(word)
        if not clean:
            return
        prompts = [f"a photo of {word}" for word in clean]
        tokens = clip.tokenize(prompts, truncate=True).to(self.device)
        with torch.no_grad():
            embeds = self.model.encode_text(tokens).float()
            embeds = torch.nn.functional.normalize(embeds, dim=-1, eps=1e-6)
        self.keyword_texts = clean
        self.keyword_text_embeds = embeds.detach().cpu()

    def suggest_keywords(self, image_feat: torch.Tensor, top_k: int) -> List[str]:
        if self.keyword_text_embeds is None or top_k <= 0 or image_feat is None:
            return []
        embeds = self.keyword_text_embeds.to(self.device)
        feat = image_feat.to(self.device)
        scores = torch.matmul(embeds, feat.unsqueeze(-1)).squeeze(-1)
        k = min(top_k, scores.size(0))
        if k <= 0:
            return []
        values, indices = torch.topk(scores, k)
        return [self.keyword_texts[idx] for idx in indices.tolist()]


def combined_score(
    output: CaptionOutput,
    logprob_weight: float,
    clip_weight: float,
    length_penalty: float,
) -> float:
    score = 0.0
    if logprob_weight != 0.0:
        normalized = output.avg_log_prob
        if length_penalty > 0.0:
            adjusted = length_penalty_score(output.total_log_prob, output.length, length_penalty)
            normalized = adjusted / max(1, output.length)
        score += logprob_weight * normalized
    if clip_weight != 0.0 and output.clip_score is not None:
        score += clip_weight * output.clip_score
    return score


def rerank_candidates(
    candidates: Iterable[CaptionOutput],
    reranker: Optional[ClipReranker],
    image_clip_feat: Optional[torch.Tensor],
    logprob_weight: float,
    clip_weight: float,
    length_penalty: float,
) -> CaptionOutput:
    candidates = list(candidates)
    if reranker is not None and image_clip_feat is not None:
        pending = [c for c in candidates if c.clip_score is None]
        if pending:
            captions = [c.caption for c in pending]
            scores = reranker.score_captions(image_clip_feat, captions)
            for candidate, score in zip(pending, scores):
                candidate.clip_score = score
    best_candidate = None
    best_value = float("-inf")
    for candidate in candidates:
        value = combined_score(candidate, logprob_weight, clip_weight, length_penalty)
        if best_candidate is None or value > best_value:
            best_candidate = candidate
            best_value = value
    if best_candidate is None:
        raise RuntimeError("No candidates available for reranking.")
    return best_candidate


def _apply_repetition_penalty(logits: torch.Tensor, sequence: torch.Tensor, penalty: float) -> torch.Tensor:
    if penalty <= 1.0:
        return logits
    unique_tokens = torch.unique(sequence)
    for token_id in unique_tokens.tolist():
        token_id = int(token_id)
        token_logits = logits[..., token_id]
        logits[..., token_id] = torch.where(
            token_logits < 0,
            token_logits * penalty,
            token_logits / penalty,
        )
    return logits


def _top_k_filter(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    if top_k > 0 and top_k < logits.size(-1):
        values, indices = torch.topk(logits, top_k)
        filtered = torch.full_like(logits, float("-inf"))
        filtered.scatter_(dim=-1, index=indices, src=values)
        return filtered
    return logits


def sample_next_token(
    logits: torch.Tensor,
    temperature: float,
    top_k: int,
    repetition_penalty: float,
    sequence: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    logits = logits / max(temperature, 1e-6)
    logits = _apply_repetition_penalty(logits, sequence, repetition_penalty)
    logits = _top_k_filter(logits, top_k)
    log_probs = torch.log_softmax(logits, dim=-1)
    probs = torch.exp(log_probs)
    next_token = torch.multinomial(probs, num_samples=1)
    token_log_prob = log_probs.gather(dim=-1, index=next_token)
    return next_token, token_log_prob


def length_penalty_score(score: float, length: int, penalty: float) -> float:
    if penalty <= 0.0:
        return score
    modifier = ((5.0 + length) ** penalty) / ((5.0 + 1.0) ** penalty)
    return score / modifier


def beam_search_decode_naive(
    model: Decoder,
    tokenizer: Qwen3Tokenizer,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    repetition_penalty: float,
    length_penalty: float,
    device: torch.device,
    image_embed: torch.Tensor,
    beam_size: int,
    return_topk: int,
    image_token_count: int,
    visual_bias_beta: float,
    keyword_bias_ids: Optional[torch.Tensor],
    keyword_bias: float,
    no_repeat_ngram_size: int,
) -> List[CaptionOutput]:
    eos_id = tokenizer.encoder["<|im_end|>"]

    start = build_initial_sequence(tokenizer, image_token_count, device)
    sequences: List[Tuple[torch.Tensor, float, bool]] = [(start, 0.0, False)]
    finished: List[Tuple[torch.Tensor, float]] = []
    effective_beam = max(1, beam_size)
    temp_value = temperature if temperature > 0 else 1.0

    for _ in range(max_new_tokens):
        candidates: List[Tuple[torch.Tensor, float, bool]] = []
        for seq, score, is_finished in sequences:
            if is_finished:
                candidates.append((seq, score, True))
                continue

            token_embeds = stitch_embeddings(model, seq, image_embed, image_token_count)
            attn_mask = build_attention_mask(torch.ones_like(seq))
            attn_bias = build_attention_bias(
                seq_len=seq.size(1),
                batch_size=seq.size(0),
                image_token_count=image_token_count,
                beta=visual_bias_beta,
                device=device,
                dtype=token_embeds.dtype,
            )
            logits = model(inputs_embeds=token_embeds, attention_mask=attn_mask, attention_bias=attn_bias)
            next_logits = logits[:, -1, :] / max(temp_value, 1e-6)
            next_logits = _apply_repetition_penalty(next_logits, seq[0], repetition_penalty)
            next_logits = mask_repeated_ngrams(next_logits, seq, no_repeat_ngram_size)
            next_logits = apply_keyword_bias(next_logits, keyword_bias_ids, keyword_bias)
            next_logits = _top_k_filter(next_logits, top_k or effective_beam)
            log_probs = torch.log_softmax(next_logits, dim=-1)

            topk = min(effective_beam, log_probs.size(-1))
            values, indices = torch.topk(log_probs, k=topk, dim=-1)
            for log_prob, token_id in zip(values[0], indices[0]):
                token_id = token_id.view(1, 1)
                new_seq = torch.cat([seq, token_id], dim=-1)
                new_score = score + log_prob.item()
                done = token_id.item() == eos_id
                candidates.append((new_seq, new_score, done))

        if not candidates:
            break

        candidates.sort(
            key=lambda x: length_penalty_score(x[1], x[0].size(1), length_penalty),
            reverse=True,
        )

        next_sequences: List[Tuple[torch.Tensor, float, bool]] = []
        for seq, score, done in candidates:
            if done:
                finished.append((seq, score))
            else:
                next_sequences.append((seq, score, False))
            if len(next_sequences) + len(finished) >= effective_beam:
                break

        sequences = next_sequences if next_sequences else candidates[:effective_beam]
        if len(finished) >= effective_beam:
            break

    pool: List[Tuple[torch.Tensor, float]] = finished if finished else [(seq, score) for seq, score, _ in sequences]
    pool.sort(
        key=lambda x: length_penalty_score(x[1], x[0].size(1), length_penalty),
        reverse=True,
    )
    top_outputs: List[CaptionOutput] = []
    limit = max(1, min(return_topk, len(pool)))
    for idx in range(limit):
        seq, score = pool[idx]
        caption = decode_tokens(tokenizer, seq[0].tolist())
        length = max(1, seq.size(1) - 1)
        top_outputs.append(CaptionOutput(caption=caption, total_log_prob=score, length=length))
    return top_outputs




def beam_search_decode(
    model: Decoder,
    tokenizer: Qwen3Tokenizer,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    repetition_penalty: float,
    length_penalty: float,
    device: torch.device,
    image_embed: torch.Tensor,
    beam_size: int,
    return_topk: int,
    image_token_count: int,
    visual_bias_beta: float,
    keyword_bias_ids: Optional[torch.Tensor],
    keyword_bias: float,
    no_repeat_ngram_size: int,
) -> List[CaptionOutput]:
    eos_id = tokenizer.encoder["<|im_end|>"]
    prefix_ids = build_initial_sequence(tokenizer, image_token_count, device)
    attention_mask = torch.ones_like(prefix_ids, dtype=torch.long, device=device)
    logits, past_key_values = initial_decoder_pass(
        model,
        prefix_ids,
        image_embed,
        attention_mask,
        image_token_count,
        visual_bias_beta,
    )
    initial_state = BeamState(
        tokens=prefix_ids,
        score=0.0,
        finished=False,
        past_key_values=past_key_values,
        attention_mask=attention_mask,
        logits=logits,
    )
    sequences = [initial_state]
    finished_states: List[BeamState] = []
    effective_beam = max(1, beam_size)
    temp_value = temperature if temperature > 0 else 1.0

    def _score(state: BeamState) -> float:
        return length_penalty_score(state.score, state.tokens.size(1), length_penalty)

    for _ in range(max_new_tokens):
        candidates: List[BeamState] = []
        for state in sequences:
            if state.finished:
                candidates.append(state)
                continue
            step_logits = state.logits / max(temp_value, 1e-6)
            step_logits = _apply_repetition_penalty(step_logits.clone(), state.tokens[0], repetition_penalty)
            step_logits = mask_repeated_ngrams(step_logits, state.tokens, no_repeat_ngram_size)
            step_logits = apply_keyword_bias(step_logits, keyword_bias_ids, keyword_bias)
            step_logits = _top_k_filter(step_logits, top_k or effective_beam)
            log_probs = torch.log_softmax(step_logits, dim=-1)
            topn = min(effective_beam, log_probs.size(-1))
            values, indices = torch.topk(log_probs, k=topn, dim=-1)
            for log_prob, token_id in zip(values[0], indices[0]):
                new_state = advance_beam_state(
                    model,
                    state,
                    token_id,
                    float(log_prob.item()),
                    image_token_count,
                    visual_bias_beta,
                    eos_id,
                )
                candidates.append(new_state)

        if not candidates:
            break

        candidates.sort(key=_score, reverse=True)
        next_sequences: List[BeamState] = []
        for state in candidates:
            if state.finished:
                finished_states.append(state)
            else:
                next_sequences.append(state)
            if len(next_sequences) + len(finished_states) >= effective_beam:
                break

        if next_sequences:
            sequences = next_sequences[:effective_beam]
        else:
            sequences = candidates[:effective_beam]

        if len(finished_states) >= effective_beam:
            break

    pool = finished_states if finished_states else sequences
    pool = sorted(pool, key=_score, reverse=True)
    limit = max(1, min(return_topk, len(pool)))
    outputs: List[CaptionOutput] = []
    for state in pool[:limit]:
        caption = decode_tokens(tokenizer, state.tokens[0].tolist())
        length = max(1, state.tokens.size(1) - 1)
        outputs.append(CaptionOutput(caption=caption, total_log_prob=state.score, length=length))
    return outputs



def generate_caption(
    model: Decoder,
    tokenizer: Qwen3Tokenizer,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    device: torch.device,
    image_embed: torch.Tensor,
    beam_size: int,
    length_penalty: float,
    repetition_penalty: float,
    beam_candidates: int,
    reranker: Optional[ClipReranker],
    image_clip_feat: Optional[torch.Tensor],
    logprob_weight: float,
    clip_weight: float,
    image_token_count: int,
    visual_bias_beta: float,
    keyword_bias_ids: Optional[torch.Tensor],
    keyword_bias: float,
    no_repeat_ngram_size: int,
    deterministic: bool,
    use_kv_cache: bool,
) -> CaptionOutput:
    if use_kv_cache:
        return generate_caption_cached(
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            device=device,
            image_embed=image_embed,
            beam_size=beam_size,
            length_penalty=length_penalty,
            repetition_penalty=repetition_penalty,
            beam_candidates=beam_candidates,
            reranker=reranker,
            image_clip_feat=image_clip_feat,
            logprob_weight=logprob_weight,
            clip_weight=clip_weight,
            image_token_count=image_token_count,
            visual_bias_beta=visual_bias_beta,
            keyword_bias_ids=keyword_bias_ids,
            keyword_bias=keyword_bias,
            no_repeat_ngram_size=no_repeat_ngram_size,
            deterministic=deterministic,
        )
    return generate_caption_naive(
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        device=device,
        image_embed=image_embed,
        beam_size=beam_size,
        length_penalty=length_penalty,
        repetition_penalty=repetition_penalty,
        beam_candidates=beam_candidates,
        reranker=reranker,
        image_clip_feat=image_clip_feat,
        logprob_weight=logprob_weight,
        clip_weight=clip_weight,
        image_token_count=image_token_count,
        visual_bias_beta=visual_bias_beta,
        keyword_bias_ids=keyword_bias_ids,
        keyword_bias=keyword_bias,
        no_repeat_ngram_size=no_repeat_ngram_size,
        deterministic=deterministic,
    )


def generate_caption_cached(
    model: Decoder,
    tokenizer: Qwen3Tokenizer,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    device: torch.device,
    image_embed: torch.Tensor,
    beam_size: int,
    length_penalty: float,
    repetition_penalty: float,
    beam_candidates: int,
    reranker: Optional[ClipReranker],
    image_clip_feat: Optional[torch.Tensor],
    logprob_weight: float,
    clip_weight: float,
    image_token_count: int,
    visual_bias_beta: float,
    keyword_bias_ids: Optional[torch.Tensor],
    keyword_bias: float,
    no_repeat_ngram_size: int,
    deterministic: bool,
) -> CaptionOutput:
    eos_id = tokenizer.encoder["<|im_end|>"]
    keyword_tensor = keyword_bias_ids.to(device) if keyword_bias_ids is not None else None
    temp_value = temperature if temperature > 0 else 1.0
    input_ids = build_initial_sequence(tokenizer, image_token_count, device)
    attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=device)
    logits, past_key_values = initial_decoder_pass(
        model,
        input_ids,
        image_embed,
        attention_mask,
        image_token_count,
        visual_bias_beta,
    )

    if beam_size > 1:
        candidates = beam_search_decode_naive(
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            length_penalty=length_penalty,
            device=device,
            image_embed=image_embed,
            beam_size=beam_size,
            return_topk=max(1, min(beam_candidates, beam_size)),
            image_token_count=image_token_count,
            visual_bias_beta=visual_bias_beta,
            keyword_bias_ids=keyword_tensor,
            keyword_bias=keyword_bias,
            no_repeat_ngram_size=no_repeat_ngram_size,
        )
        return rerank_candidates(
            candidates,
            reranker,
            image_clip_feat,
            logprob_weight,
            clip_weight,
            length_penalty,
        )

    total_log_prob = 0.0
    generated = 0
    logits_last = logits
    use_sampling = (not deterministic) and (top_k > 0 or abs(temperature - 1.0) > 1e-6)

    for _ in range(max_new_tokens):
        step_logits = logits_last / max(temp_value, 1e-6)
        step_logits = _apply_repetition_penalty(step_logits.clone(), input_ids[0], repetition_penalty)
        step_logits = mask_repeated_ngrams(step_logits, input_ids, no_repeat_ngram_size)
        step_logits = apply_keyword_bias(step_logits, keyword_tensor, keyword_bias)
        step_logits = _top_k_filter(step_logits, top_k)
        base_log_probs = torch.log_softmax(step_logits, dim=-1)
        if use_sampling:
            probs = torch.exp(base_log_probs)
            next_token = torch.multinomial(probs, num_samples=1)
        else:
            next_token = torch.argmax(base_log_probs, dim=-1, keepdim=True)
        token_log_prob = base_log_probs.gather(dim=-1, index=next_token)

        input_ids = torch.cat([input_ids, next_token], dim=-1)
        attention_mask = torch.cat(
            [attention_mask, torch.ones((attention_mask.size(0), 1), dtype=attention_mask.dtype, device=device)],
            dim=-1,
        )
        logits_last, past_key_values = decoder_step_with_cache(
            model,
            next_token,
            attention_mask,
            past_key_values,
            image_token_count,
            visual_bias_beta,
        )
        total_log_prob += float(token_log_prob.item())
        generated += 1
        if next_token.item() == eos_id:
            break

    caption = decode_tokens(tokenizer, input_ids[0].tolist())
    length = max(1, generated)
    greedy_output = CaptionOutput(caption=caption, total_log_prob=total_log_prob, length=length)
    return rerank_candidates(
        [greedy_output],
        reranker,
        image_clip_feat,
        logprob_weight,
        clip_weight,
        length_penalty,
    )

def generate_caption_naive(
    model: Decoder,
    tokenizer: Qwen3Tokenizer,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    device: torch.device,
    image_embed: torch.Tensor,
    beam_size: int,
    length_penalty: float,
    repetition_penalty: float,
    beam_candidates: int,
    reranker: Optional[ClipReranker],
    image_clip_feat: Optional[torch.Tensor],
    logprob_weight: float,
    clip_weight: float,
    image_token_count: int,
    visual_bias_beta: float,
    keyword_bias_ids: Optional[torch.Tensor],
    keyword_bias: float,
    no_repeat_ngram_size: int,
    deterministic: bool,
) -> CaptionOutput:
    eos_id = tokenizer.encoder["<|im_end|>"]
    input_ids = build_initial_sequence(tokenizer, image_token_count, device)
    keyword_tensor = keyword_bias_ids.to(device) if keyword_bias_ids is not None else None
    temp_value = temperature if temperature > 0 else 1.0

    if beam_size > 1:
        candidates = beam_search_decode(
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            length_penalty=length_penalty,
            device=device,
            image_embed=image_embed,
            beam_size=beam_size,
            return_topk=max(1, min(beam_candidates, beam_size)),
            image_token_count=image_token_count,
            visual_bias_beta=visual_bias_beta,
            keyword_bias_ids=keyword_tensor,
            keyword_bias=keyword_bias,
            no_repeat_ngram_size=no_repeat_ngram_size,
        )
        return rerank_candidates(
            candidates,
            reranker,
            image_clip_feat,
            logprob_weight,
            clip_weight,
            length_penalty,
        )

    total_log_prob = 0.0
    generated = 0
    for _ in range(max_new_tokens):
        attention_mask = torch.ones_like(input_ids)
        token_embeds = stitch_embeddings(model, input_ids, image_embed, image_token_count)
        attn_mask = build_attention_mask(attention_mask)
        attn_bias = build_attention_bias(
            seq_len=input_ids.size(1),
            batch_size=input_ids.size(0),
            image_token_count=image_token_count,
            beta=visual_bias_beta,
            device=device,
            dtype=token_embeds.dtype,
        )
        logits = model(inputs_embeds=token_embeds, attention_mask=attn_mask, attention_bias=attn_bias)
        next_logits = logits[:, -1, :] / max(temp_value, 1e-6)
        penalized_logits = _apply_repetition_penalty(next_logits.clone(), input_ids[0], repetition_penalty)
        penalized_logits = mask_repeated_ngrams(penalized_logits, input_ids, no_repeat_ngram_size)
        penalized_logits = apply_keyword_bias(penalized_logits, keyword_tensor, keyword_bias)
        penalized_logits = _top_k_filter(penalized_logits, top_k)
        base_log_probs = torch.log_softmax(penalized_logits, dim=-1)
        use_sampling = (not deterministic) and (top_k > 0 or abs(temperature - 1.0) > 1e-6)
        if use_sampling:
            probs = torch.exp(base_log_probs)
            next_token = torch.multinomial(probs, num_samples=1)
        else:
            next_token = torch.argmax(base_log_probs, dim=-1, keepdim=True)
        token_log_prob = base_log_probs.gather(dim=-1, index=next_token)

        input_ids = torch.cat([input_ids, next_token], dim=-1)
        total_log_prob += float(token_log_prob.item())
        generated += 1
        if next_token.item() == eos_id:
            break

    caption = decode_tokens(tokenizer, input_ids[0].tolist())
    length = max(1, generated)
    greedy_output = CaptionOutput(caption=caption, total_log_prob=total_log_prob, length=length)
    return rerank_candidates(
        [greedy_output],
        reranker,
        image_clip_feat,
        logprob_weight,
        clip_weight,
        length_penalty,
    )


def main():
    args = parse_args()
    device = resolve_device(args.device)
    set_seed(args.seed, args.deterministic)

    tokenizer = Qwen3Tokenizer(str(args.vocab), str(args.merges))
    model, ckpt = build_model(args.base_checkpoint, args.lora_checkpoint, device)
    metadata = ckpt.get("metadata") or {}
    image_token_count = args.image_token_count if args.image_token_count is not None else metadata.get("image_token_count", 4)
    visual_bias_beta = args.visual_bias_beta if args.visual_bias_beta is not None else metadata.get("visual_bias_beta", 0.4)
    args.image_token_count = image_token_count
    args.visual_bias_beta = visual_bias_beta
    vit_params = ckpt.get("vit_config")
    if vit_params is not None:
        vit_cfg = VisionBackboneConfig(**vit_params)
        if args.vit_weights is not None:
            vit_cfg.weights_path = str(args.vit_weights)
    else:
        vit_cfg = VisionBackboneConfig(
            model_name=args.vit_model,
            pretrained=args.vit_pretrained,
            trainable=False,
            weights_path=str(args.vit_weights) if args.vit_weights else None,
        )
    image_encoder, image_projector = build_image_backbone(model.config.hidden_size, device, vit_cfg)
    projector_state = load_state_payload(ckpt.get("image_projector"))
    encoder_state = load_state_payload(ckpt.get("image_encoder"))
    if projector_state is None:
        raise RuntimeError("Checkpoint is missing projector weights. Please retrain with the updated pipeline.")
    def _load_cast(module, state_dict):
        target_state = module.state_dict()
        casted = {k: state_dict[k].to(dtype=target_state[k].dtype) for k in target_state.keys()}
        module.load_state_dict(casted)

    _load_cast(image_projector, projector_state)
    if encoder_state is not None:
        _load_cast(image_encoder, encoder_state)
    elif vit_cfg.trainable:
        raise RuntimeError("Checkpoint missing fine-tuned ViT weights, but configuration expects trainable encoder.")
    image_encoder.eval()
    image_projector.eval()

    image_transform = get_image_transform(vit_cfg.model_name, is_train=False)

    #image_names = load_annotation(args.annotation_file)

    # Load image list: prefer annotation_file; otherwise, scan images_root for .jpg
    image_names: List[str]
    try:
        if args.annotation_file is not None and args.annotation_file.exists():
            image_names = load_annotation(args.annotation_file)
        else:
            print("[INFO] No valid annotation_file provided; scanning images_root for .jpg files...")
            image_names = list_image_names_from_dir(args.images_root)
    except Exception as e:
        # If annotation_file was given but broken, fall back to scanning as well
        print(f"[WARN] Failed to load annotation_file ({e}). Falling back to directory scan...")
        image_names = list_image_names_from_dir(args.images_root)


    if args.max_samples is not None:
        image_names = image_names[: args.max_samples]
    predictions: Dict[str, str] = {}
    stats: Dict[str, CaptionOutput] = {}
    generation_order: List[str] = []
    reranker: Optional[ClipReranker] = None
    clip_image_cache: Dict[str, torch.Tensor] = {}
    keyword_bias_cache: Dict[str, torch.Tensor] = {}
    keyword_candidates: List[str] = []
    if args.clip_rerank:
        reranker = ClipReranker(device=args.clip_device)
        keyword_candidates = load_keyword_candidates(args.keyword_source, args.keyword_limit)
        if keyword_candidates:
            reranker.register_keywords(keyword_candidates)

    batch_size = max(1, args.batch_size)
    start_time = time.time()
    clip_preprocess = reranker.preprocess if reranker is not None else None
    loader_kwargs = {
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": max(0, args.loader_workers),
        "pin_memory": device.type == "cuda",
        "collate_fn": inference_collate,
    }
    if loader_kwargs["num_workers"] > 0:
        loader_kwargs["prefetch_factor"] = max(1, args.prefetch_factor)
    dataset = InferenceDataset(image_names, args.images_root, image_transform, clip_preprocess)
    dataloader = DataLoader(dataset, **loader_kwargs)

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Generating captions"):
            pixel_values = batch["pixel_values"].to(device)
            image_features = image_encoder(pixel_values)
            image_embeds = image_projector(image_features)
            clip_feats = None
            if reranker is not None and "clip_pixel_values" in batch:
                clip_feats = reranker.encode_preprocessed(batch["clip_pixel_values"])
            names = batch["image_names"]

            for idx, image_name in enumerate(names):
                image_embed = image_embeds[idx : idx + 1]
                clip_feat = None
                if clip_feats is not None and idx < clip_feats.size(0):
                    clip_feat = clip_feats[idx]
                    clip_image_cache[image_name] = clip_feat
                keyword_tensor = keyword_bias_cache.get(image_name)
                if reranker is not None and clip_feat is not None and keyword_tensor is None:
                    keywords = reranker.suggest_keywords(clip_feat, args.keyword_topk)
                    keyword_ids = keyword_ids_from_strings(keywords, tokenizer)
                    if keyword_ids:
                        keyword_tensor = torch.tensor(keyword_ids, dtype=torch.long)
                        keyword_bias_cache[image_name] = keyword_tensor
                caption_output = generate_caption(
                    model=model,
                    tokenizer=tokenizer,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    device=device,
                    image_embed=image_embed,
                    beam_size=args.beam_size,
                    length_penalty=args.length_penalty,
                    repetition_penalty=args.repetition_penalty,
                    beam_candidates=args.beam_candidates,
                    reranker=reranker,
                    image_clip_feat=clip_feat,
                    logprob_weight=args.logprob_weight,
                    clip_weight=args.clip_weight,
                    image_token_count=args.image_token_count,
                    visual_bias_beta=args.visual_bias_beta,
                    keyword_bias_ids=keyword_tensor,
                    keyword_bias=args.keyword_bias,
                    no_repeat_ngram_size=args.no_repeat_ngram_size,
                    deterministic=args.deterministic,
                    use_kv_cache=args.use_kv_cache,
                )
                predictions[image_name] = caption_output.caption
                stats[image_name] = caption_output
                generation_order.append(image_name)

    retry_fraction = max(0.0, min(1.0, args.retry_fraction))
    retry_count = int(math.ceil(len(generation_order) * retry_fraction)) if generation_order else 0
    if retry_count > 0 and args.retry_beam_size > 0:
        def _quality(name: str) -> float:
            output = stats[name]
            if reranker is not None and output.clip_score is None:
                clip_feat = clip_image_cache.get(name)
                if clip_feat is not None:
                    output.clip_score = reranker.score_caption(clip_feat, output.caption)
            return combined_score(output, args.logprob_weight, args.clip_weight, args.length_penalty)

        retry_targets = sorted(
            generation_order,
            key=_quality,
        )[:retry_count]
        if retry_targets:
            print(
                f"[INFO] Retrying {len(retry_targets)} samples (fraction={retry_fraction:.2f}) "
                f"with beam_size={args.retry_beam_size} and max_new_tokens={args.retry_max_new_tokens}"
            )
            retry_beam = max(1, args.retry_beam_size)
            retry_tokens = max(1, args.retry_max_new_tokens)
            with torch.no_grad():
                for image_name in tqdm(retry_targets, desc="Retry decoding"):
                    image_path = args.images_root / f"{image_name}.jpg"
                    if not image_path.exists():
                        raise FileNotFoundError(f"Image not found: {image_path}")
                    with Image.open(image_path) as image:
                        image = image.convert("RGB")
                        pixel = image_transform(image).unsqueeze(0).to(device)
                        if reranker is not None:
                            clip_feat = clip_image_cache.get(image_name)
                            if clip_feat is None:
                                clip_encoded = reranker.encode_images([image.copy()])
                                clip_feat = clip_encoded[0] if clip_encoded.size(0) > 0 else None
                                if clip_feat is not None:
                                    clip_image_cache[image_name] = clip_feat
                    image_features = image_encoder(pixel)
                    image_embed = image_projector(image_features)
                    keyword_tensor = keyword_bias_cache.get(image_name)
                    keyword_for_decode = keyword_tensor.to(device) if keyword_tensor is not None else None
                    caption_output = generate_caption(
                        model=model,
                        tokenizer=tokenizer,
                        max_new_tokens=retry_tokens,
                        temperature=args.temperature,
                        top_k=args.top_k,
                        device=device,
                        image_embed=image_embed,
                        beam_size=retry_beam,
                        length_penalty=args.length_penalty,
                        repetition_penalty=args.repetition_penalty,
                        beam_candidates=max(1, min(args.beam_candidates, retry_beam)),
                        reranker=reranker,
                        image_clip_feat=clip_image_cache.get(image_name),
                        logprob_weight=args.logprob_weight,
                        clip_weight=args.clip_weight,
                        image_token_count=args.image_token_count,
                        visual_bias_beta=args.visual_bias_beta,
                        keyword_bias_ids=keyword_for_decode,
                        keyword_bias=args.keyword_bias,
                        no_repeat_ngram_size=args.no_repeat_ngram_size,
                        deterministic=args.deterministic,
                        use_kv_cache=args.use_kv_cache,
                    )
                    best_output = rerank_candidates(
                        [stats[image_name], caption_output],
                        reranker,
                        clip_image_cache.get(image_name),
                        args.logprob_weight,
                        args.clip_weight,
                        args.length_penalty,
                    )
                    predictions[image_name] = best_output.caption
                    stats[image_name] = best_output

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with args.output_json.open("w", encoding="utf-8") as f:
        json.dump(predictions, f, ensure_ascii=False, indent=2)
    print(f"[Done] Saved predictions to {args.output_json}")
    elapsed = time.time() - start_time
    print(f"[Timer] Total inference time: {elapsed:.2f}s ({elapsed/60:.2f} min)")


if __name__ == "__main__":
    main()
