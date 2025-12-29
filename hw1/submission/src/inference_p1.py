import argparse
import torch
import torch.nn as nn
from torchvision import models, transforms
import pandas as pd
from PIL import Image
import os
from pathlib import Path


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


def load_model(ckpt_path):
    backbone = models.resnet50()
    backbone.fc = nn.Identity()
    model = nn.Sequential(
        backbone,
        nn.Dropout(p=0.2),
        nn.Linear(2048, 65)
    )
    ckpt = safe_load_ckpt(ckpt_path)

    # 嘗試讀取 student/model 權重（DINO 格式）
    state_dict = ckpt.get("student", ckpt.get("model", ckpt))
    if state_dict is not None:
        filtered = {k.replace("backbone.", ""): v for k, v in state_dict.items() if "backbone" in k}
        model[0].load_state_dict(filtered, strict=False)

    # 嘗試直接載入完整 linear probe 權重
    try:
        model.load_state_dict(ckpt, strict=False)
    except Exception as e:
        print("[WARN] Could not fully load checkpoint:", e)

    return model

def main(args):
    csv_file = args.csv_file.strip()
    img_dir = args.img_dir.strip()
    output_csv = args.output_csv.strip()

    df = pd.read_csv(csv_file)

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406),
                             (0.229, 0.224, 0.225)),
    ])

    class TestDataset(torch.utils.data.Dataset):
        def __init__(self, df, img_dir, transform):
            self.df = df
            self.img_dir = img_dir
            self.transform = transform
        def __len__(self): return len(self.df)
        def __getitem__(self, idx):
            filename = self.df.iloc[idx, 1]
            img_id = self.df.iloc[idx, 0]
            path = os.path.join(self.img_dir, filename)
            image = Image.open(path).convert("RGB")
            return self.transform(image), filename, img_id

    dataset = TestDataset(df, img_dir, transform)
    loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=False)

    # 取得上一層資料夾 + checkpoint
    current_dir = Path(__file__).resolve().parent
    parent_dir = current_dir.parent
    ckpt_path = parent_dir / args.ckpt_name

    model = load_model(str(ckpt_path))
    model.eval()

    preds = []
    with torch.no_grad():
        for imgs, fnames, ids in loader:
            outputs = model(imgs)
            labels = outputs.argmax(1).cpu().numpy()
            for i in range(len(fnames)):
                preds.append((int(ids[i]), fnames[i], int(labels[i])))


    out_df = pd.DataFrame(preds, columns=["id","filename","label"])
    out_df.to_csv(output_csv, index=False)
    print(f"[INFO] Saved predictions to {output_csv}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv_file", type=str, required=True)
    parser.add_argument("--img_dir", type=str, required=True)
    parser.add_argument("--output_csv", type=str, required=True)
    parser.add_argument("--ckpt_name", type=str, default="hw1_ckpt.pth",
                        help="checkpoint file name located in parent directory")
    args = parser.parse_args()
    main(args)
