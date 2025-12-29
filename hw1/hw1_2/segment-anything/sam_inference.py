import os
import argparse
import cv2
import numpy as np
from glob import glob
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

def overlay_masks(image, masks):
    """把 SAM 產生的多個 mask 疊加到原圖"""
    overlay = image.copy()
    for m in masks:
        mask = m["segmentation"].astype(np.uint8) * 255
        color = np.random.randint(0, 255, (1, 3), dtype=np.uint8)
        overlay[mask > 0] = overlay[mask > 0] * 0.5 + color * 0.5
    return overlay

def main(args):
    # 準備 SAM
    sam = sam_model_registry["vit_h"](checkpoint=args.ckpt)
    mask_generator = SamAutomaticMaskGenerator(sam)

    os.makedirs(args.save_dir, exist_ok=True)
    img_paths = sorted(glob(os.path.join(args.data_dir, "*_sat.jpg")))
    print(f"Found {len(img_paths)} images in {args.data_dir}")

    for img_path in img_paths:
        image = cv2.imread(img_path)
        if image is None:
            print(f"[Warning] Cannot read {img_path}")
            continue
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        masks = mask_generator.generate(image)
        print(f"{os.path.basename(img_path)} -> {len(masks)} masks")

        # 疊加結果
        overlay = overlay_masks(image, masks)

        # 存檔
        fname = os.path.basename(img_path).replace("_sat.jpg", "_sam.png")
        save_path = os.path.join(args.save_dir, fname)
        cv2.imwrite(save_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True, help="input image directory")
    parser.add_argument("--ckpt", type=str, required=True, help="SAM checkpoint path")
    parser.add_argument("--save_dir", type=str, required=True, help="output directory")
    args = parser.parse_args()
    main(args)
