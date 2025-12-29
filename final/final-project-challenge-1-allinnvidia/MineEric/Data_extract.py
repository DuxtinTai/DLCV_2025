import json
import os
import random

input_path = './DLCV_Final1/train.json'  # 訓練集 JSON 路徑
output_dir = './DLCV_Final1/train_split' # 輸出資料夾
os.makedirs(output_dir, exist_ok=True)


with open(input_path, 'r', encoding='utf-8') as f:
    data = json.load(f)
    # 過濾掉 image 為 '034000.png' 的項目
    data = [item for item in data if item.get('image') != '034000.png']

print(f'Total samples after filtering: {len(data)}')

# 依 category 分類
categories = {'left_right': [], 'count': [], 'distance': [], 'mcq': []}
for item in data:
    cat = item.get('category')
    if cat in categories:
        categories[cat].append(item)

split_num = 10
splits = [[] for _ in range(split_num)]

# 每類型分成五等分，均勻分配到 splits
for cat_items in categories.values():
    random.shuffle(cat_items)
    split_size = len(cat_items) // split_num
    for i in range(split_num):
        start = i * split_size
        end = (i + 1) * split_size if i < split_num - 1 else len(cat_items)
        splits[i].extend(cat_items[start:end])

# 最後再打亂每個 split 並存檔
for i, split_data in enumerate(splits):
    random.shuffle(split_data)
    output_path = os.path.join(output_dir, f'train_split_{i+1}.json')
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(split_data, f, ensure_ascii=False, indent=2)
    print(f'File {output_path} saved, {len(split_data)} samples.')