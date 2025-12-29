from __future__ import annotations

import os
import re
from typing import Dict

import torch
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from .config import RunConfig
from .prompt_builder import SYSTEM_PROMPT


class QwenBaseline:
    def __init__(self, config: RunConfig):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        quant_mode = os.getenv("QUANT_MODE", "").strip().lower()
        device_map_env = os.getenv("DEVICE_MAP", "").strip()
        device_map = None
        if device_map_env:
            lowered = device_map_env.lower()
            if lowered in {"auto", "balanced", "balanced_low_0", "sequential"}:
                device_map = lowered
            elif lowered in {"cuda", "gpu", "cuda:0", "0"}:
                device_map = {"": 0}
            elif lowered == "cpu":
                device_map = {"": "cpu"}
            else:
                match = re.fullmatch(r"cuda:(\d+)", lowered)
                if match:
                    device_map = {"": int(match.group(1))}
                else:
                    raise ValueError(f"Unsupported DEVICE_MAP={device_map_env!r}")
        quant_config = None
        if quant_mode:
            try:
                from transformers import BitsAndBytesConfig
            except Exception as exc:  # pylint: disable=broad-except
                raise RuntimeError("QUANT_MODE set but BitsAndBytesConfig not available") from exc
            if quant_mode in {"8bit", "int8", "8"}:
                cpu_offload = os.getenv("INT8_CPU_OFFLOAD", "").strip() == "1"
                quant_config = BitsAndBytesConfig(
                    load_in_8bit=True,
                    llm_int8_enable_fp32_cpu_offload=cpu_offload,
                )
            elif quant_mode in {"4bit", "int4", "4"}:
                quant_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.float16,
                )
            else:
                raise ValueError(f"Unsupported QUANT_MODE={quant_mode!r}")
        device_map_arg = None
        if quant_config is not None:
            # Default to GPU0 to avoid unexpected CPU/disk offload with 8-bit weights.
            device_map_arg = device_map or {"": 0}
        elif device_map is not None:
            device_map_arg = device_map
        attn_impl = os.getenv("QWEN_ATTN_IMPL", "").strip() or "sdpa"
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(config.model_path),
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map=device_map_arg,
            attn_implementation=attn_impl,
            **({} if quant_config is None else {"quantization_config": quant_config}),
        )
        if quant_config is None and device_map_arg is None:
            self.model = self.model.to(self.device)
        else:
            # For sharded/quantized models, send inputs to the first parameter device.
            self.device = next(self.model.parameters()).device
        self.model.eval()
        use_fast = os.getenv("QWEN_USE_FAST", "").strip()
        if use_fast:
            use_fast_flag = use_fast not in {"0", "false", "False"}
        else:
            use_fast_flag = False
        self.processor = AutoProcessor.from_pretrained(
            str(config.model_path),
            use_fast=use_fast_flag,
        )

    def run(
        self,
        user_prompt: str,
        rgb_image,
        depth_image,
    ) -> str:
        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_prompt},
                    {"type": "image", "image": rgb_image},
                    {"type": "image", "image": depth_image},
                ],
            },
        ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        gen_kwargs: Dict = dict(
            max_new_tokens=self.config.max_new_tokens,
            eos_token_id=self.processor.tokenizer.eos_token_id,
            pad_token_id=self.processor.tokenizer.pad_token_id,
        )
        if self.config.temperature > 0:
            gen_kwargs.update(
                do_sample=True,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
            )
        else:
            gen_kwargs["do_sample"] = False
        with torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)
        generated = outputs[:, inputs["input_ids"].shape[1] :]
        responses = self.processor.batch_decode(
            generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        return responses[0]
