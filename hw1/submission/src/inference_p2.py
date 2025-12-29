"""
Inference script for DLCV 2025 HW1 Problem 2 (Semantic Segmentation)
- Uses trained DeepLabV3-ResNet101 checkpoint to generate segmentation masks.
- Conforms to TA's requirement for hw1_2.sh:
  bash hw1_2.sh $1 $2
  $1: input test image directory containing xxxx_sat.jpg
  $2: output directory to save xxxx_mask.png

Usage example:
--------------
python3 inference_p2_deeplab101.py \
    --data_dir ./p2_data/test \
    --save_dir ./output_p2 \
    --ckpt ./deeplab_checkpoints/best_resnet101.pth
"""
import os
import argparse
import numpy as np
from glob import glob

import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models.segmentation import deeplabv3_resnet101
from PIL import Image

# ===================== Color Map =====================
CLS_COLOR = {
    0: [0, 255, 255],   # Urban
    1: [255, 255, 0],   # Agriculture
    2: [255, 0, 255],   # Rangeland
    3: [0, 255, 0],     # Forest
    4: [0, 0, 255],     # Water
    5: [255, 255, 255], # Barren
    6: [0, 0, 0],       # Unknown
}

# ===================== Utils =====================
def tensor_to_mask(pred: torch.Tensor) -> np.ndarray:
    """Convert predicted tensor (H,W) into RGB mask."""
    pred = pred.cpu().numpy().astype(np.uint8)
    mask_rgb = np.zeros((pred.shape[0], pred.shape[1], 3), dtype=np.uint8)
    for cls, color in CLS_COLOR.items():
        mask_rgb[pred == cls] = color
    return mask_rgb


def get_deeplabv3_resnet101(num_classes=7):
    """DeepLabV3 ResNet101 for inference"""
    model = deeplabv3_resnet101(weights=None, aux_loss=None)  # inference 不需要預訓練/aux
    model.classifier[4] = nn.Conv2d(256, num_classes, kernel_size=1)
    return model


def safe_load_ckpt(path):
    try:
        return torch.load(path, map_location="cpu")
    except FileNotFoundError:
        # 嘗試自動處理掉 \r
        alt_path = str(path).strip() + "\r"
        if os.path.exists(alt_path):
            print(f"[WARN] Found checkpoint with trailing \\r, using: {alt_path}")
            return torch.load(alt_path, map_location="cpu")
        raise
# ===================== Main =====================
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = args.data_dir.strip()
    save_dir = args.save_dir.strip()

    # Model
    model = get_deeplabv3_resnet101(num_classes=7)
    state = safe_load_ckpt(args.ckpt)
    model.load_state_dict(state, strict=False)
    model.to(device)
    model.eval()

    # Transform
    tf = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
    ])

    os.makedirs(save_dir, exist_ok=True)

    img_paths = sorted(glob(os.path.join(data_dir, '*_sat.jpg')))
    print(f"Found {len(img_paths)} images.")

    with torch.no_grad():
        for img_path in img_paths:
            img = Image.open(img_path).convert("RGB")
            inp = tf(img).unsqueeze(0).to(device)
            out = model(inp)["out"]  # DeepLabV3 輸出 dict
            pred = torch.argmax(out, dim=1).squeeze(0)

            mask_rgb = tensor_to_mask(pred)

            fname = os.path.basename(img_path).replace('_sat.jpg', '_mask.png')
            save_path = os.path.join(save_dir, fname)
            Image.fromarray(mask_rgb).save(save_path)
            print(f"Saved {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, required=True, help="input image directory")
    parser.add_argument('--save_dir', type=str, required=True, help="output mask directory")
    parser.add_argument('--ckpt', type=str, required=True, help="path to checkpoint .pth")
    args = parser.parse_args()
    main(args)
