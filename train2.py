import os
import argparse
from pathlib import Path
from tqdm import tqdm
import pickle 

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision import transforms as T

import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.metrics import classification_report, confusion_matrix

# -------------------------
# Model: custom CNN
# -------------------------
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, pool=True):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel, padding=kernel//2, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(2) if pool else nn.Identity()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        x = self.pool(x)
        return x

class SELite(nn.Module):
    """Small squeeze-excite block (channel attention)"""
    def __init__(self, ch, reduction=8):
        super().__init__()
        self.fc1 = nn.Conv2d(ch, ch // reduction, 1)
        self.fc2 = nn.Conv2d(ch // reduction, ch, 1)
    def forward(self, x):
        s = F.adaptive_avg_pool2d(x, 1)
        s = F.relu(self.fc1(s), inplace=True)
        s = torch.sigmoid(self.fc2(s))
        return x * s

class CustomCNN(nn.Module):
    def __init__(self, num_classes=100, dropout=0.3):
        super().__init__()
        # Input assumed RGB 3x224x224
        self.stem = nn.Sequential(
            ConvBlock(3, 32, pool=True),   # 112
            ConvBlock(32, 48, pool=True),  # 56
        )
        self.body = nn.Sequential(
            ConvBlock(48, 64, pool=True),  # 28
            ConvBlock(64, 96, pool=True),  # 14
            ConvBlock(96, 160, pool=True), # 7
        )
        self.se = SELite(160, reduction=8)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(160, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout*0.5),
            nn.Linear(256, num_classes)
        )
        self._init_weights()

    def forward(self, x):
        x = self.stem(x)
        x = self.body(x)
        x = self.se(x)
        x = self.head(x)
        return x

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

# -------------------------
# Data: Albumentations transforms & PyTorch Dataset wrapper
# -------------------------
from torchvision.datasets import ImageFolder
from torch.utils.data import WeightedRandomSampler

def make_transforms(img_size=224):
    train_tf = A.Compose([
        A.RandomResizedCrop(size=(img_size, img_size), scale=(0.8, 1.0), ratio=(0.9,1.1)),
        A.Rotate(limit=12, p=0.6),
        A.Affine(scale=(0.9, 1.1),translate_percent={"x": 0.05, "y": 0.05},rotate=0,p=0.3),
        A.RandomBrightnessContrast(p=0.6),
        A.GaussNoise(p=0.2),
        A.CoarseDropout(max_holes=1,max_height=int(img_size * 0.15), max_width=int(img_size * 0.15),
                         min_height=int(img_size * 0.1), min_width=int(img_size * 0.1),p=0.5),
        A.Normalize(),
        ToTensorV2()
    ])
    val_tf = A.Compose([A.Resize(height = img_size, width = img_size), A.Normalize(), ToTensorV2()])
    return train_tf, val_tf

class AlbumentationsDataset(ImageFolder):
    def __init__(self, root, transform=None):
        super().__init__(root)
        self.alb_transform = transform

    def __getitem__(self, index):
        path, target = self.samples[index]
        from PIL import Image
        img = Image.open(path).convert("RGB")
        img = np.array(img)
        if self.alb_transform:
            img = self.alb_transform(image=img)['image']
        return img, target

# -------------------------
# Training + utils
# -------------------------
import numpy as np

def make_dataloaders(root, batch_size=64, img_size=224, num_workers=4):
    train_tf, val_tf = make_transforms(img_size)
    train_dir = os.path.join(root, 'train')
    val_dir   = os.path.join(root, 'val')

    train_ds = AlbumentationsDataset(train_dir, transform=train_tf)
    val_ds   = AlbumentationsDataset(val_dir, transform=val_tf)

    # Weighted sampler for class imbalance
    labels = [s[1] for s in train_ds.samples]
    class_sample_count = np.array([labels.count(i) for i in range(len(train_ds.classes))])
    weight = 1.0 / (class_sample_count + 1e-9)
    samples_weight = np.array([weight[t] for t in labels])
    samples_weight = torch.from_numpy(samples_weight).double()
    sampler = WeightedRandomSampler(samples_weight, num_samples=len(samples_weight), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=num_workers, pin_memory=True,prefetch_factor=2,persistent_workers=True)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True,prefetch_factor=2,persistent_workers=True)

    return train_loader, val_loader, train_ds.classes

def train_one_epoch(model, loader, optimizer, criterion, device, scaler=None):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    pbar = tqdm(loader, desc="train")
    for imgs, labels in pbar:
        imgs = imgs.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        if scaler:
            with torch.cuda.amp.autocast():
                outputs = model(imgs)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        running_loss += loss.item() * imgs.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += imgs.size(0)
        pbar.set_postfix(loss=running_loss/total, acc=correct/total)
    return running_loss / total, correct/total

def validate(model, loader, criterion, device):
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    with torch.no_grad():
        pbar = tqdm(loader, desc="val")
        for imgs, labels in pbar:
            imgs = imgs.to(device)
            labels = labels.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            val_loss += loss.item() * imgs.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += imgs.size(0)
            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())
            pbar.set_postfix(loss=val_loss/total, acc=correct/total)
    return val_loss / total, correct/total, np.array(all_labels), np.array(all_preds)

# -------------------------
# Main entry
# -------------------------
def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_loader, val_loader, classes = make_dataloaders(args.data_root, batch_size=args.batch_size, img_size=args.img_size, num_workers=args.workers)
    num_classes = len(classes)
    model = CustomCNN(num_classes=num_classes, dropout=args.dropout).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    scaler = torch.cuda.amp.GradScaler() if args.mixed_precision and torch.cuda.is_available() else None
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    best_val_acc = 0.0
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device, scaler=scaler)
        val_loss, val_acc, y_true, y_pred = validate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(f"Train loss {train_loss:.4f} acc {train_acc:.4f} | Val loss {val_loss:.4f} acc {val_acc:.4f}")
        scheduler.step()

        # save best
        # save best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'model_state': model.state_dict(),
                'classes': classes,
                'optimizer_state': optimizer.state_dict(),
                'scheduler_state': scheduler.state_dict(),
            }, args.checkpoint_path)
            print(f"Saved best model with acc {best_val_acc:.4f}")

    # ---- save metrics as JSON ----
    metrics_path = Path(r"C:\Sign Language\Metrics\best_metrics").with_suffix(".pkl")
    with open(metrics_path, "wb") as f:
        pickle.dump(history, f)
    print(f"Training metrics saved to {metrics_path}")        

    # final report
    print("Evaluating best model on validation set for full report...")
    ckpt = torch.load(args.checkpoint_path, map_location=device)
    model.load_state_dict(ckpt['model_state'])
    _, _, y_true, y_pred = validate(model, val_loader, criterion, device)
    print(classification_report(y_true, y_pred, target_names=classes))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, required=True)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--img_size', type=int, default=224)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--checkpoint_path', type=str, default=r'C:\Sign Language\CheckPoints\best_custom_cnn.pth')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--mixed_precision', action='store_true')
    args = parser.parse_args()
    main(args)




# save as train_custom_cnn.py and run: python train_custom_cnn.py --data_root /path/to/data --epochs 40 