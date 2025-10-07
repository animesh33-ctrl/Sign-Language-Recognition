"""
Training script for EdgeSignNet (static hand sign classification)
- From scratch, no pretraining
- PyTorch Lightning for clean training loop
- Research-paper ready: metrics, augmentations, reproducibility
- Includes test-time evaluation: classification report + confusion matrix saved to disk

Author: <your name>
License: MIT
"""
import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.datasets as datasets
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import numpy as np

# -----------------------
# Import EdgeSignNet from model file
# -----------------------
from model import EdgeSignNet, count_params  # assumes model.py has the EdgeSignNet definition

# -----------------------
# Lightning Module
# -----------------------
class LitEdgeSignNet(pl.LightningModule):
    def __init__(self, num_classes=39, lr=3e-4, weight_decay=0.05, label_smoothing=0.05):
        super().__init__()
        self.save_hyperparameters()
        self.model = EdgeSignNet(num_classes=num_classes, width=0.75)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.val_preds, self.val_targets = [], []

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.criterion(logits, y)
        acc = (logits.argmax(1) == y).float().mean()
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("train_acc", acc, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.criterion(logits, y)
        preds = logits.argmax(1)
        acc = (preds == y).float().mean()
        self.val_preds.append(preds.cpu())
        self.val_targets.append(y.cpu())
        self.log("val_loss", loss, prog_bar=True)
        self.log("val_acc", acc, prog_bar=True)

    def on_validation_epoch_end(self):
        if len(self.val_preds) == 0:
            return
        preds = torch.cat(self.val_preds)
        targets = torch.cat(self.val_targets)
        self.val_preds, self.val_targets = [], []

        report = classification_report(targets, preds, output_dict=True, zero_division=0)
        cm = confusion_matrix(targets, preds)

        # log per-class F1 to TensorBoard
        if isinstance(self.logger, TensorBoardLogger):
            tb = self.logger.experiment
            for cls_idx, metrics in report.items():
                if isinstance(metrics, dict) and "f1-score" in metrics:
                    tb.add_scalar(f"F1/class_{cls_idx}", metrics["f1-score"], self.current_epoch)

            # log confusion matrix heatmap
            fig = plot_confusion_matrix(cm, title=f"Val Confusion Matrix (epoch={self.current_epoch})")
            tb.add_figure("ConfusionMatrix", fig, self.current_epoch)
            plt.close(fig)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.trainer.max_epochs)
        return {"optimizer": optimizer, "lr_scheduler": scheduler}

# -----------------------
# DataModule
# -----------------------
class HandSignDataModule(pl.LightningDataModule):
    def __init__(self, data_dir: str = "./data", batch_size: int = 64, num_workers: int = 8, img_size: int = 224):
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.img_size = img_size

        self.train_transforms = T.Compose([
            T.RandomResizedCrop(img_size, scale=(0.6, 1.0)),
            T.RandomHorizontalFlip(p=0.5),
            T.ColorJitter(0.2, 0.2, 0.2, 0.1),
            T.RandomErasing(p=0.1),
            T.ToTensor(),
            T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

        self.val_transforms = T.Compose([
            T.Resize(int(img_size * 1.15)),
            T.CenterCrop(img_size),
            T.ToTensor(),
            T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

    def setup(self, stage=None):
        if stage == "fit" or stage is None:
            self.train_set = datasets.ImageFolder(os.path.join(self.data_dir, "train"), transform=self.train_transforms)
            self.val_set = datasets.ImageFolder(os.path.join(self.data_dir, "val"), transform=self.val_transforms)
        if stage == "test" or stage is None:
            self.test_set = datasets.ImageFolder(os.path.join(self.data_dir, "test"), transform=self.val_transforms)

    def train_dataloader(self):
        return DataLoader(self.train_set, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers, pin_memory=True)

    def val_dataloader(self):
        return DataLoader(self.val_set, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers, pin_memory=True)

    def test_dataloader(self):
        return DataLoader(self.test_set, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers, pin_memory=True)

# -----------------------
# Utilities
# -----------------------
def plot_confusion_matrix(cm, title="Confusion Matrix"):
    import matplotlib.pyplot as plt
    import seaborn as sns
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=False, cmap="Blues", ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    return fig

def save_report_and_cm(preds, targets, class_names, out_dir="results"):
    os.makedirs(out_dir, exist_ok=True)
    report = classification_report(targets, preds, target_names=class_names, output_dict=True, zero_division=0)
    cm = confusion_matrix(targets, preds)
    # save JSON report
    with open(os.path.join(out_dir, "classification_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    # save cm figure
    fig = plot_confusion_matrix(cm, title="Test Confusion Matrix")
    fig.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=200)
    plt.close(fig)
    print(f"Saved report and confusion matrix to {out_dir}")

# -----------------------
# Test helper
# -----------------------
def run_test(trainer: pl.Trainer, checkpoint_path: str, data_module: HandSignDataModule, class_names=None, out_dir="results"):
    # load best checkpoint
    model = LitEdgeSignNet.load_from_checkpoint(checkpoint_path)
    model.eval()
    model.freeze()

    # attach trainer and datamodule
    trainer.test(model, datamodule=data_module)

    # manually compute predictions for full report (to ensure we capture them)
    loader = data_module.test_dataloader()
    preds_all = []
    targets_all = []
    with torch.no_grad():
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            preds = logits.argmax(1).cpu().numpy()
            preds_all.append(preds)
            targets_all.append(y.numpy())
    preds_all = np.concatenate(preds_all)
    targets_all = np.concatenate(targets_all)

    if class_names is None:
        # try to read class names from folder structure
        class_names = sorted(os.listdir(os.path.join(data_module.data_dir, "test")))

    save_report_and_cm(preds_all, targets_all, class_names, out_dir=out_dir)

# -----------------------
# Main
# -----------------------
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./dataset")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--max_epochs", type=int, default=150)
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--test_only", action='store_true')
    parser.add_argument("--ckpt", type=str, default=None, help="Path to checkpoint for testing")
    parser.add_argument("--out_dir", type=str, default="results")
    args = parser.parse_args()

    data = HandSignDataModule(data_dir=args.data_dir, batch_size=args.batch_size, num_workers=8, img_size=args.img_size)
    model = LitEdgeSignNet(num_classes=39, lr=3e-4, weight_decay=0.05)

    print("Params:", count_params(model.model))

    checkpoint_cb = ModelCheckpoint(
        monitor="val_acc",
        mode="max",
        save_top_k=3,
        filename="edgesignnet-{epoch:02d}-{val_acc:.3f}"
    )
    lr_monitor = LearningRateMonitor(logging_interval="epoch")
    logger = TensorBoardLogger("logs", name="EdgeSignNet")

    trainer = pl.Trainer(
        accelerator="gpu" if torch.cuda.is_available() and args.gpus>0 else "cpu",
        devices=args.gpus if torch.cuda.is_available() and args.gpus>0 else None,
        precision=16,  # mixed precision
        max_epochs=args.max_epochs,
        logger=logger,
        callbacks=[checkpoint_cb, lr_monitor],
        log_every_n_steps=20
    )

    if args.test_only:
        if args.ckpt is None:
            raise ValueError("Please provide --ckpt path when --test_only is set")
        data.setup(stage='test')
        run_test(trainer, args.ckpt, data, out_dir=args.out_dir)
    else:
        trainer.fit(model, datamodule=data)
        # after training, optionally run final test on best checkpoint
        best_ckpt = checkpoint_cb.best_model_path
        if best_ckpt:
            print("Running final test on best checkpoint:", best_ckpt)
            data.setup(stage='test')
            run_test(trainer, best_ckpt, data, out_dir=args.out_dir)
