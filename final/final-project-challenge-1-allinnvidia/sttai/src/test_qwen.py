import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from pathlib import Path
model_path = Path('/home/sttai/DLCV_FINAL/Qwen')
print('Loading model from', model_path)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_path,
    torch_dtype=torch.float32,
)
model.eval()
processor = AutoProcessor.from_pretrained(model_path)
messages = [
    {
        'role': 'user',
        'content': [
            {
                'type': 'image',
                'image': 'https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg',
            },
            {
                'type': 'text',
                'text': '請用中文描述這張圖片。',
            },
        ],
    }
]
text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
image_inputs, video_inputs = process_vision_info(messages)
inputs = processor(
    text=[text],
    images=image_inputs,
    videos=video_inputs,
    padding=True,
    return_tensors='pt',
)
inputs = inputs.to(model.device)
print('Prepared keys:', list(inputs.keys()))
print('input_ids shape:', inputs.input_ids.shape)
print('Running generation...')
with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=32,
        do_sample=False,
        eos_token_id=processor.tokenizer.eos_token_id,
        pad_token_id=processor.tokenizer.pad_token_id,
    )
trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, outputs)]
print('First 10 token ids:', trimmed[0][:10])
responses = processor.batch_decode(trimmed, skip_special_tokens=False, clean_up_tokenization_spaces=False)
print('Model reply raw:')
print(responses[0])
