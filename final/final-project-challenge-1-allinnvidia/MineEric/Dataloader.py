import os
import json
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
from pycocotools import mask as maskUtils

class SpatialRGPTDataset(Dataset):
	def __init__(self, json_path, image_dir, depth_dir):
		with open(json_path, 'r', encoding='utf-8') as f:
			self.data = json.load(f)
		self.image_dir = image_dir
		self.depth_dir = depth_dir
		self.target_size = (216, 384)

	def __len__(self):
		return len(self.data)

	def __getitem__(self, idx):
		item = self.data[idx]
		# 讀RGB圖
		img_path = os.path.join(self.image_dir, item['image'])
		image = Image.open(img_path).convert('RGB')
		image = image.resize(self.target_size, Image.BICUBIC)
		
		# 讀深度圖
		depth_name = item['image'].replace('.png', '_depth.png')
		depth_path = os.path.join(self.depth_dir, depth_name)
		depth = Image.open(depth_path)
		depth = depth.resize(self.target_size, Image.NEAREST)
		depth = np.array(depth)
		# 解析 RLE mask並resize到216x384
		masks = []
		  # (H, W)
		for rle in item['rle']:
			mask = maskUtils.decode(rle)
			mask_img = Image.fromarray(mask.astype(np.uint8))
			mask_resized = mask_img.resize(self.target_size, Image.NEAREST)
			mask_bin = (np.array(mask_resized) > 0).astype(np.uint8)
			masks.append(mask_bin)
		masks = np.stack(masks, axis=0)  # (num_regions, H, W)
		# 取對話
		question = None
		answer = None
		for conv in item['conversations']:
			if conv['from'] == 'human':
				question = conv['value']
			elif conv['from'] == 'gpt':
				answer = conv['value']
		# 標準答案
		normalized_answer = item.get('normalized_answer', None)
		# 類別
		category = item.get('category', None)
		return {
			'image': image,
			'depth': depth,
			'masks': masks,
			'question': question,
			'answer': answer,
			'normalized_answer': normalized_answer,
			'category': category,
			'id': item.get('id', None)
		}
