import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
model_path = '/home/sttai/DLCV_FINAL/Qwen'
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_path, torch_dtype=torch.float32)
processor = AutoProcessor.from_pretrained(model_path)
messages = [
    {
        'role': 'user',
        'content': [{'type': 'text', 'text': '你好，請簡短介紹你自己。'}],
    }
]
text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[text], padding=True, return_tensors='pt')
with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=16,
        do_sample=False,
        eos_token_id=processor.tokenizer.eos_token_id,
        pad_token_id=processor.tokenizer.pad_token_id,
    )
trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, outputs)]
print('token ids:', trimmed[0].tolist())
print('decoded:', processor.batch_decode(trimmed, skip_special_tokens=False)[0])
