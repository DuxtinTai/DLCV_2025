#!/usr/bin/env python3

from __future__ import annotations

from typing import Optional

import torch
from torch import nn


def expand_image_tokens(image_embeds: torch.Tensor, image_token_count: int) -> torch.Tensor:
    if image_token_count <= 0:
        raise ValueError("image_token_count must be positive.")
    if image_token_count == 1:
        return image_embeds.unsqueeze(1)
    batch, hidden = image_embeds.shape
    expanded = image_embeds.unsqueeze(1).repeat(1, image_token_count, 1)
    offsets = torch.linspace(-0.5, 0.5, steps=image_token_count, device=image_embeds.device, dtype=image_embeds.dtype)
    expanded = expanded + 0.02 * offsets.view(1, image_token_count, 1)
    return expanded


def stitch_embeddings(
    model: nn.Module,
    input_ids: torch.Tensor,
    image_embeds: torch.Tensor,
    image_token_count: int,
) -> torch.Tensor:
    token_embeds = model.embed_tokens(input_ids)
    expanded = expand_image_tokens(image_embeds, image_token_count)
    if expanded.size(0) != token_embeds.size(0):
        raise ValueError("Batch size mismatch between token and image embeddings.")
    if token_embeds.size(1) < image_token_count:
        raise ValueError("Sequence too short for configured image_token_count.")
    token_embeds[:, :image_token_count, :] = expanded
    return token_embeds


def build_attention_bias(
    seq_len: int,
    batch_size: int,
    image_token_count: int,
    beta: float,
    device: torch.device,
    dtype: torch.dtype,
    query_len: Optional[int] = None,
) -> Optional[torch.Tensor]:
    if beta <= 0.0 or image_token_count <= 0 or seq_len <= image_token_count:
        return None
    q_len = query_len if query_len is not None else seq_len
    bias = torch.zeros((batch_size, 1, q_len, seq_len), device=device, dtype=dtype)
    bias[:, :, :, :image_token_count] = beta
    return bias


def build_attention_mask(attention_mask: torch.Tensor, past_key_values_length: int = 0) -> torch.Tensor:
    batch, total_len = attention_mask.shape
    device = attention_mask.device
    query_len = total_len - past_key_values_length
    base = torch.triu(torch.ones((total_len, total_len), device=device, dtype=torch.bool), diagonal=1)
    causal = base[-query_len:, :].unsqueeze(0).unsqueeze(0).expand(batch, 1, query_len, total_len)
    key_padding = attention_mask.eq(0).unsqueeze(1).unsqueeze(2).expand(batch, 1, query_len, total_len)
    return causal | key_padding


def pooled_text_representation(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
    image_token_count: int,
) -> torch.Tensor:
    if hidden_states.size(1) <= image_token_count:
        return hidden_states.mean(dim=1)
    text_states = hidden_states[:, image_token_count:, :]
    text_mask = attention_mask[:, image_token_count:].unsqueeze(-1).to(hidden_states.dtype)
    denom = text_mask.sum(dim=1).clamp(min=1.0)
    return (text_states * text_mask).sum(dim=1) / denom
