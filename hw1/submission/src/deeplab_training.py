import os
import argparse
import torch
from glob import glob
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models.segmentation import deeplabv3_resnet50
from tqdm import tqdm
import numpy as np
from PIL import Image

# ===================== Dataset =====================
# 定義 color -> class id 對應
COLOR2ID = {
    (0, 255, 255): 0,   # Urban
    (255, 255, 0): 1,   # Agriculture
    (255, 0, 255): 2,   # Rangeland
    (0, 255, 0): 3,     # Forest
    (0, 0, 255): 4,     # Water
    (255, 255, 255): 5, # Barren
    (0, 0, 0): 6,       # Unknown
}

class SegDataset(Dataset):
    def __init__(self, img_dir, transform=None):
        self.img_paths = sorted(glob(os.path.join(img_dir, '*_sat.jpg')))
        self.mask_paths = [p.replace('_sat.jpg', '_mask.png') for p in self.img_paths]
        self.transform = transform

    def __getitem__(self, idx):
        img = Image.open(self.img_paths[idx]).convert("RGB")
        mask = Image.open(self.mask_paths[idx]).convert("RGB")  # 注意保持RGB

        if self.transform:
            img = self.transform(img)

        # 把 mask 轉 class id
        mask_np = np.array(mask)
        mask_id = np.zeros(mask_np.shape[:2], dtype=np.int64)
        for color, cls_id in COLOR2ID.items():
            mask_id[(mask_np == color).all(axis=-1)] = cls_id

        mask = torch.as_tensor(mask_id, dtype=torch.long)

        return img, mask

    def __len__(self):
        return len(self.img_paths)


# ===================== Model =====================
def get_deeplabv3_model(num_classes=7, pretrained=True):
    """
    DeepLabV3 with ResNet50 backbone
    """
    model = deeplabv3_resnet50(weights="DEFAULT" if pretrained else None)
    # 修改 classifier 輸出成 num_classes
    model.classifier[4] = nn.Conv2d(256, num_classes, kernel_size=1)
    return model

# ===================== Training =====================
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, total_pixels, correct_pixels = 0, 0, 0
    for imgs, masks in tqdm(loader, desc="Train", leave=False):
        imgs, masks = imgs.to(device), masks.to(device)

        optimizer.zero_grad()
        outputs = model(imgs)["out"]  # DeepLabV3 輸出是 dict
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * imgs.size(0)
        preds = outputs.argmax(1)
        correct_pixels += (preds == masks).sum().item()
        total_pixels += masks.numel()

    return total_loss / len(loader.dataset), correct_pixels / total_pixels


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, total_pixels, correct_pixels = 0, 0, 0
    n_classes = 7
    intersection = torch.zeros(n_classes).to(device)
    union = torch.zeros(n_classes).to(device)

    with torch.no_grad():
        for imgs, masks in tqdm(loader, desc="Val", leave=False):
            imgs, masks = imgs.to(device), masks.to(device)
            outputs = model(imgs)["out"]
            loss = criterion(outputs, masks)
            total_loss += loss.item() * imgs.size(0)

            preds = outputs.argmax(1)
            correct_pixels += (preds == masks).sum().item()
            total_pixels += masks.numel()

            for cls in range(n_classes):
                pred_inds = preds == cls
                target_inds = masks == cls
                inter = (pred_inds & target_inds).sum().item()
                uni = (pred_inds | target_inds).sum().item()
                if uni > 0:
                    intersection[cls] += inter
                    union[cls] += uni

    iou = (intersection / (union + 1e-6)).mean().item()
    acc = correct_pixels / total_pixels
    return total_loss / len(loader.dataset), acc, iou

# ===================== Main =====================
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # dataset (加一些基本 augmentation)
    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
    ])
    val_tf = transforms.Compose([
        transforms.ToTensor(),
    ])

    train_set = SegDataset(os.path.join(args.data_dir, "train"), transform=train_tf)
    val_set = SegDataset(os.path.join(args.data_dir, "validation"), transform=val_tf)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=4)

    # model
    model = get_deeplabv3_model(num_classes=7, pretrained=True).to(device)

    # loss & optimizer
    criterion = nn.CrossEntropyLoss(ignore_index=255)  # 忽略無效標籤
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    # scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5, verbose=True
    )

    best_miou = 0.0
    os.makedirs(args.save_dir, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, val_miou = evaluate(model, val_loader, criterion, device)

        print(f"Epoch {epoch}/{args.epochs}: "
              f"Train Loss {train_loss:.4f}, Val Loss {val_loss:.4f}, "
              f"Val Acc {val_acc:.4f}, Val mIoU {val_miou:.4f}")

        scheduler.step(val_miou)

        # save checkpoint
        ckpt_path = os.path.join(args.save_dir, "last.pth")
        torch.save(model.state_dict(), ckpt_path)
        if val_miou > best_miou:
            best_miou = val_miou
            best_path = os.path.join(args.save_dir, "best.pth")
            torch.save(model.state_dict(), best_path)
            print(f"  ✅ Saved new best model (mIoU={best_miou:.4f})")

# ===================== Entry =====================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--save_dir", type=str, default="./deeplab_checkpoints")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()
    main(args)
