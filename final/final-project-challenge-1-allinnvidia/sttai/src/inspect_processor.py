from transformers import AutoProcessor
from qwen_vl_utils import process_vision_info
messages = [
    {
        'role': 'user',
        'content': [
            {
                'type': 'image',
                'image': 'https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg',
            },
            { 'type': 'text', 'text': '請用中文描述這張圖片。' },
        ],
    }
]
processor = AutoProcessor.from_pretrained('/home/sttai/DLCV_FINAL/Qwen')
text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
print('Text length:', len(text))
print(text[:400])
image_inputs, video_inputs = process_vision_info(messages)
print('images entries:', len(image_inputs))
print('videos entries:', len(video_inputs))
