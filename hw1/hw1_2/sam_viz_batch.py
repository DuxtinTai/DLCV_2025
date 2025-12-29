import os
import argparse
import imageio.v2 as imageio
import numpy as np
from glob import glob
from viz_mask import read_masks, viz_data, cls_color  # 直接用助教給的程式

def main(args):
    os.makedirs(args.save_dir, exist_ok=True)

    # 找所有 *_sat.jpg
    img_paths = sorted(glob(os.path.join(args.data_dir, "*_sat.jpg")))
    for img_path in img_paths:
        base = os.path.basename(img_path).replace("_sat.jpg", "")
        mask_path = os.path.join(args.pred_dir, base + "_sam.png")
        if not os.path.exists(mask_path):
            print(f"[Skip] {mask_path} not found")
            continue

        img = imageio.imread(img_path)
        seg = imageio.imread(mask_path)
        masks = read_masks(seg)

        # 疊加每個類別
        for c in np.unique(masks):
            mask = np.zeros((img.shape[0], img.shape[1]))
            ind = np.where(masks == c)
            mask[ind[0], ind[1]] = 1
            img = viz_data(img, mask, color=cls_color[c])

        out_path = os.path.join(args.save_dir, base + "_viz.png")
        imageio.imsave(out_path, np.uint8(img))
        print(f"Saved {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True, help="原始 validation 圖片資料夾")
    parser.add_argument("--pred_dir", type=str, required=True, help="SAM 輸出 segmentation 資料夾")
    parser.add_argument("--save_dir", type=str, required=True, help="輸出可視化資料夾")
    args = parser.parse_args()
    main(args)
