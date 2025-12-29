#!/usr/bin/env python3

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, Tuple

import torch
from torch import nn


class LoRALinear(nn.Module):
    """
    Lightweight wrapper that augments an existing Linear layer with LoRA adapters.
    """

    def __init__(self, base_layer: nn.Linear, rank: int, alpha: float, dropout: float) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive.")
        if alpha is None:
            raise ValueError("LoRA alpha must be specified.")

        self.base = base_layer
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        in_features = base_layer.in_features
        out_features = base_layer.out_features

        self.lora_A = nn.Linear(in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, out_features, bias=False)

        self.reset_parameters()
        self.freeze_base()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def freeze_base(self) -> None:
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.base(x)
        lora_out = self.lora_B(self.lora_A(self.dropout(x))) * self.scaling
        return residual + lora_out


@dataclass
class LoRAConfig:
    rank: int = 4
    alpha: float | None = 8.0
    dropout: float = 0.05
    target_modules: Tuple[str, ...] = (
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    )
    rank_overrides: Dict[str, int] = field(default_factory=dict)
    alpha_overrides: Dict[str, float] = field(default_factory=dict)
    alpha_multiplier: float | None = None


def apply_lora(model: nn.Module, config: LoRAConfig) -> None:
    """
    Recursively traverse decoder layers and wrap selected linear modules with LoRA adapters.
    """

    for name, module in model.named_modules():
        for target in config.target_modules:
            if not name.endswith(target):
                continue

            parent_path = name.split(".")[:-1]
            attr_name = name.split(".")[-1]
            parent = model
            for attr in parent_path:
                parent = getattr(parent, attr)

            base_layer = getattr(parent, attr_name)
            if isinstance(base_layer, LoRALinear):
                # Already wrapped
                continue

            if not isinstance(base_layer, nn.Linear):
                raise TypeError(f"Expected nn.Linear for LoRA injection, got {type(base_layer)} at {name}")

            local_rank = config.rank_overrides.get(target, config.rank)
            if local_rank <= 0:
                break
            if config.alpha is not None:
                local_alpha = config.alpha_overrides.get(target, config.alpha)
            elif config.alpha_multiplier is not None:
                local_alpha = config.alpha_overrides.get(target, local_rank * config.alpha_multiplier)
            else:
                local_alpha = config.alpha_overrides.get(target, float(local_rank))

            wrapped = LoRALinear(base_layer, local_rank, local_alpha, config.dropout)
            setattr(parent, attr_name, wrapped)
            break  # target matched, no need to check remaining targets


def iter_lora_modules(model: nn.Module):
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            yield name, module


def lora_state_dict(model: nn.Module) -> dict:
    state = {}
    for prefix, module in iter_lora_modules(model):
        for name, param in module.named_parameters():
            if not name.startswith("lora_"):
                continue
            state[f"{prefix}.{name}"] = param.detach().to(dtype=torch.float16).cpu()
    return state


def load_lora_state_dict(model: nn.Module, state_dict: dict, strict: bool = True) -> None:
    collected_keys = set()
    missing = []

    for prefix, module in iter_lora_modules(model):
        for name, param in module.named_parameters():
            if not name.startswith("lora_"):
                continue
            full_name = f"{prefix}.{name}"
            if full_name in state_dict:
                param.data.copy_(state_dict[full_name].to(device=param.device, dtype=param.dtype))
                collected_keys.add(full_name)
            elif strict:
                missing.append(full_name)

    if strict:
        unexpected = [k for k in state_dict.keys() if k not in collected_keys]
        if unexpected or missing:
            raise RuntimeError(f"Missing LoRA keys: {missing}; unexpected keys: {unexpected}")
