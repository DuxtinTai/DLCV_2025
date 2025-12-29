import torch
import numpy as np
import torch.nn as nn
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

class VLMModel(nn.Module):
    def __init__(self, device):
        super().__init__()

        self.model_name = "Qwen/Qwen3-VL-4B-Instruct"

        self.processor = AutoProcessor.from_pretrained(
            self.model_name,
            torch_dtype="Auto",
            trust_remote_code=True
        )

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16
        )

        self.vl_model = Qwen3VLForConditionalGeneration.from_pretrained(
            self.model_name,
            quantization_config=bnb_config,
            device_map=device,
            trust_remote_code=True
        )
        self.vl_model = prepare_model_for_kbit_training(self.vl_model)

        lora_config = LoraConfig(
            r=6,
            lora_alpha=8,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj"
            ],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM"
        )

        self.vl_model = get_peft_model(self.vl_model, lora_config)
        self.vl_model.print_trainable_parameters()
        
    def compute_region_spatial_tokens(self, masks, depth):
        """
        masks: (N, H, W) numpy (已經 resize)
        depth: numpy (H, W) (已經 resize)
        return: list[str]
        """
        
        depth_np = np.array(depth)
        H, W = depth_np.shape
        tokens = []
        for i, mask in enumerate(masks):
            ys, xs = np.where(mask > 0)
            if len(xs) == 0:
                continue
            cx = xs.mean() / W
            cy = ys.mean() / H
            mean_depth = depth_np[ys, xs].mean() / 1000.0  # 假設 mm → m
            area = len(xs) / (H * W)
            # 離散化（很重要，LLM 比較吃這種）
            lr = "left" if cx < 0.33 else "right" if cx > 0.66 else "center"
            fb = "front" if mean_depth < 3.0 else "back"
            token = (
                f"[REGION_{i}: {lr}, {fb}, "
                f"depth={mean_depth:.2f}m, area={area:.2f}]"
            )
            tokens.append(token)
        return tokens
     
    def forward(self, image, depth, masks, question, answer_text=None, max_new_tokens=64):
        # 1. 計算空間 Token
        region_tokens = self.compute_region_spatial_tokens(masks, depth)

        system_content = (
            "You are a Spatial Reasoning Assistant."
        )

        spatial_info = (
            "The following regions have spatial attributes (depth/position):\n"
            + "\n".join(region_tokens) + "\n\n"
        )
        # 將空間資訊與原始問題合併
        full_user_text = f"{spatial_info}Question: {question}"

        messages = [
            {
                "role": "system",
                "content": system_content
            },
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": full_user_text},
                ],
            }
        ]

        if answer_text is not None:
            messages.append({
                "role": "assistant",
                "content": [{"type": "text", "text": answer_text}],
                "loss": True
            })

        # 產生 chat prompt
        text = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=(answer_text is None),
            tokenize=False
        )
        # 用 processor 處理 vision input
        image_inputs = [image]
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            return_tensors="pt"
        )
        inputs = inputs.to(self.vl_model.device)

        if answer_text is not None:
            # 訓練模式：labels masking
            labels = inputs["input_ids"].clone()
            # 取得 prompt（不含 assistant 回答）長度
            prompt_messages = messages[:-1]  # 不含最後一個 assistant
            prompt_text = self.processor.apply_chat_template(
                prompt_messages,
                add_generation_prompt=True,
                tokenize=False
            )
            prompt_inputs = self.processor(
                text=[prompt_text],
                images=image_inputs,
                return_tensors="pt"
            )
            prompt_length = prompt_inputs["input_ids"].shape[1]
            labels[:, :prompt_length] = -100
            outputs = self.vl_model(
                **inputs,
                labels=labels
            )
            return outputs
        else:
            # 推論模式
            outputs = self.vl_model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False
            )
            # 只取新生成部分
            generated_ids_trimmed = outputs[:, inputs["input_ids"].shape[1]:]
            response = self.processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            return response[0]