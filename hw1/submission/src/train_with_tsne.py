import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from PIL import Image
import os
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

# ===== Dataset 定義 =====
class OfficeHomeDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        self.data = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        filename = self.data.iloc[idx, 1]
        label = int(self.data.iloc[idx, 2])
        img_path = os.path.join(self.img_dir, filename)
        try:
            image = Image.open(img_path).convert("RGB")
        except:
            print(f"[Warning] Broken image: {img_path}, replaced with black image")
            image = Image.new("RGB", (224, 224), (0, 0, 0))
        if self.transform:
            image = self.transform(image)
        return image, label


# ===== Feature 抽取 (倒數第二層) =====
def extract_features(model, dataloader, device):
    model.eval()
    feats, labels = [], []
    with torch.no_grad():
        for imgs, labs in dataloader:
            imgs = imgs.to(device)
            outputs = model[0](imgs)  # 取 backbone 輸出 (2048 維)
            feats.append(outputs.cpu())
            labels.append(labs)
    feats = torch.cat(feats).numpy()
    labels = torch.cat(labels).numpy()
    return feats, labels


# ===== t-SNE 視覺化 =====
def tsne_visualize(features, labels, title, save_path):
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    reduced = tsne.fit_transform(features)

    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(reduced[:, 0], reduced[:, 1], c=labels,
                          cmap="tab20", s=5, alpha=0.7)
    plt.colorbar(scatter, label="Class")
    plt.title(title)
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[INFO] Saved t-SNE plot to {save_path}")


# ===== 主程式 =====
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 建立 t-SNE 輸出資料夾
    os.makedirs("tsne_results", exist_ok=True)

    # --- Data Augmentation
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.4, 0.4, 0.2, 0.1),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406),
                             (0.229, 0.224, 0.225)),
    ])
    val_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406),
                             (0.229, 0.224, 0.225)),
    ])

    # --- Dataset / Loader
    train_dataset = OfficeHomeDataset(
        csv_file=os.path.join(args.data_root, "train.csv"),
        img_dir=os.path.join(args.data_root, "train"),
        transform=train_tf
    )
    val_dataset = OfficeHomeDataset(
        csv_file=os.path.join(args.data_root, "val.csv"),
        img_dir=os.path.join(args.data_root, "val"),
        transform=val_tf
    )
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                            shuffle=False, num_workers=args.num_workers, pin_memory=True)

    # --- 建 backbone
    backbone = models.resnet50()
    backbone.fc = nn.Identity()

    # --- 如果不是 A，則載入 checkpoint
    if not args.no_pretrain:
        ckpt = torch.load(args.ckpt, map_location="cpu")
        state_dict = ckpt.get("student", ckpt.get("model", ckpt))
        filtered = {k.replace("backbone.", ""): v for k, v in state_dict.items() if "backbone" in k}
        backbone.load_state_dict(filtered, strict=False)
        print("[INFO] Loaded pretrained weights from", args.ckpt)
    else:
        print("[INFO] Training from scratch (Setting A)")

    # --- 接 linear classifier with Dropout
    model = nn.Sequential(
        backbone,
        nn.Dropout(p=args.dropout),
        nn.Linear(2048, 65)
    ).to(device)

    # --- Optimizer 與 requires_grad 控制
    if args.no_pretrain:
        # Setting A: scratch
        for param in backbone.parameters():
            param.requires_grad = True
        optimizer = optim.AdamW(model.parameters(),
                                lr=args.lr_head, weight_decay=args.weight_decay)

    elif not args.finetune:
        # Linear probe
        for param in backbone.parameters():
            param.requires_grad = False
        optimizer = optim.AdamW(model[-1].parameters(),
                                lr=args.lr_head, weight_decay=args.weight_decay)

    else:
        # Fine-tune
        for param in backbone.parameters():
            param.requires_grad = True
        backbone_params, head_params = [], []
        for name, param in model.named_parameters():
            if "2" in name:  # 最後 linear 層
                head_params.append(param)
            else:
                backbone_params.append(param)
        optimizer = optim.AdamW([
            {"params": backbone_params, "lr": args.lr_backbone, "weight_decay": args.weight_decay},
            {"params": head_params, "lr": args.lr_head, "weight_decay": args.weight_decay},
        ])

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    best_val_acc = 0.0
    best_path = f"{args.save_prefix}_best.pth"
    last_path = f"{args.save_prefix}_last.pth"

    # ===== 訓練迴圈 =====
    for epoch in range(args.epochs):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, preds = outputs.max(1)
            total += labels.size(0)
            correct += (preds == labels).sum().item()

        train_loss = running_loss / len(train_loader)
        train_acc = correct / total

        # --- Validation
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                _, preds = outputs.max(1)
                val_total += labels.size(0)
                val_correct += (preds == labels).sum().item()

        val_loss /= len(val_loader)
        val_acc = val_correct / val_total

        print(f"Epoch {epoch+1}/{args.epochs} | "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_path)
            print(f"[INFO] New best model saved at epoch {epoch+1}, Val Acc = {best_val_acc:.4f}")

        # ===== 每個 epoch 都跑一次 t-SNE =====
        if epoch == 0 or (epoch + 1) % 10 == 0:
            feats, labs = extract_features(model, val_loader, device)
            tsne_visualize(feats, labs,
                        f"t-SNE of {args.save_prefix} (epoch {epoch+1})",
                        f"tsne_results/{args.save_prefix}_epoch{epoch+1}.png")

    torch.save(model.state_dict(), last_path)
    print(f"Training finished | Best Val Acc: {best_val_acc:.4f}")


# ===== 執行參數 =====
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="checkpoint.pth")
    parser.add_argument("--no_pretrain", action="store_true")
    parser.add_argument("--finetune", action="store_true")
    parser.add_argument("--data_root", type=str,
                        default="/home/sttai/data_2025/p1_data/office")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr_backbone", type=float, default=3e-5)
    parser.add_argument("--lr_head", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--label_smoothing", type=float, default=0.1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--save_prefix", type=str, default="model")
    args = parser.parse_args()
    main(args)
