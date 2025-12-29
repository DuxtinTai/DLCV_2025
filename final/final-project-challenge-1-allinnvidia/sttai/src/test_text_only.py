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
        max_new_tokens=64,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        eos_token_id=processor.tokenizer.eos_token_id,
        pad_token_id=processor.tokenizer.pad_token_id,
    )
trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, outputs)]
responses = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)
print(responses[0])
