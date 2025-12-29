"""
Training script for DLCV 2025 HW1 Problem 2 (Semantic Segmentation)
- Model A: U-Net baseline

Usage example:
--------------
python3 train_p2.py \
    --data_dir ./p2_data \
    --save_dir ./checkpoints \
    --epochs 50 --batch_size 4 --lr 1e-3

Notes:
- Assumes unet.py is in the same directory.
- Trains U-Net on p2_data/train and evaluates on p2_data/validation.
- Saves checkpoints: best.pth (highest val mIoU), last.pth
"""
import os
import argparse
import numpy as np
from glob import glob

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

from unet import UNet

# ===================== Dataset =====================
class SegDataset(Dataset):
    def __init__(self, img_dir, transform=None, target_transform=None):
        self.img_paths = sorted(glob(os.path.join(img_dir, '*_sat.jpg')))
        self.mask_paths = [p.replace('_sat.jpg', '_mask.png') for p in self.img_paths]
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img = Image.open(self.img_paths[idx]).convert("RGB")
        mask = Image.open(self.mask_paths[idx]).convert("RGB")

        if self.transform:
            img = self.transform(img)
        if self.target_transform:
            mask = self.target_transform(mask)

        return img, mask

# ===================== Mask to class =====================
def mask_to_class(mask):
    mask = np.array(mask)
    mask = (mask >= 128).astype(int)
    mask = 4 * mask[:, :, 0] + 2 * mask[:, :, 1] + mask[:, :, 2]
    label = np.zeros((mask.shape[0], mask.shape[1]), dtype=np.int64)
    label[mask == 3] = 0  # Urban land
    label[mask == 6] = 1  # Agriculture
    label[mask == 5] = 2  # Rangeland
    label[mask == 2] = 3  # Forest
    label[mask == 1] = 4  # Water
    label[mask == 7] = 5  # Barren
    label[mask == 0] = 6  # Unknown


    # 保險：把不在 [0,6] 的值全設為 Unknown
    label = np.clip(label, 0, 6)
    return torch.from_numpy(label)

class ToTensorTarget:
    def __call__(self, mask):
        return mask_to_class(mask)

# ===================== Training =====================
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    for imgs, masks in loader:
        imgs, masks = imgs.to(device), masks.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * imgs.size(0)
    return total_loss / len(loader.dataset)

@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    ious = []
    for imgs, masks in loader:
        imgs, masks = imgs.to(device), masks.to(device)
        outputs = model(imgs)
        loss = criterion(outputs, masks)
        total_loss += loss.item() * imgs.size(0)

        preds = torch.argmax(outputs, dim=1)
        iou = mean_iou(preds, masks, num_classes=6)  # exclude Unknown=6 from mean
        ious.append(iou)
    return total_loss / len(loader.dataset), np.mean(ious)

# ===================== mIoU =====================
def mean_iou(preds, labels, num_classes=6):
    ious = []
    for cls in range(num_classes):
        pred_inds = (preds == cls)
        target_inds = (labels == cls)
        intersection = (pred_inds & target_inds).sum().item()
        union = pred_inds.sum().item() + target_inds.sum().item() - intersection
        if union == 0:
            ious.append(1.0)
        else:
            ious.append(intersection / union)
    return np.mean(ious)

# ===================== Main =====================
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_tf = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
    ])
    target_tf = transforms.Compose([
        transforms.Resize((512, 512)),
        ToTensorTarget()
    ])

    train_set = SegDataset(os.path.join(args.data_dir, 'train'), train_tf, target_tf)
    val_set = SegDataset(os.path.join(args.data_dir, 'validation'), train_tf, target_tf)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=4)

    model = UNet(in_channels=3, num_classes=7, base_c=64).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)

    best_miou = 0
    os.makedirs(args.save_dir, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_miou = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        print(f"Epoch {epoch}/{args.epochs}: Train Loss {train_loss:.4f}, Val Loss {val_loss:.4f}, Val mIoU {val_miou:.4f}")

        # Save checkpoint
        torch.save(model.state_dict(), os.path.join(args.save_dir, 'last.pth'))
        if val_miou > best_miou:
            best_miou = val_miou
            torch.save(model.state_dict(), os.path.join(args.save_dir, 'best.pth'))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--save_dir', type=str, default='./checkpoints')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-3)
    args = parser.parse_args()
    main(args)
