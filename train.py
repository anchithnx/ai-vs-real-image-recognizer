# src/train.py
# Beginner-friendly training script: linear-probe (head-only) on a pretrained ViT backbone.
# Usage (example):
# python src/train.py --manifest data/manifest.csv --epochs 8 --batch-size 32 --output-dir experiments/run1

import argparse
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
import timm

from datasets import ImageManifestDataset, build_transforms

# Optional sklearn imports are used for metrics; if missing, script still runs with accuracy only
try:
    from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix
    _HAVE_SKLEARN = True
except Exception:
    _HAVE_SKLEARN = False

# reproducibility
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Note: full determinism can slow performance
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=str, default="data/manifest.csv", help="CSV manifest listing images and labels")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3, help="LR for head when linear-probing")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--model-name", type=str, default="vit_base_patch16_224", help="timm model name")
    p.add_argument("--pretrained", action="store_true", help="load pretrained weights from timm")
    p.add_argument("--output-dir", type=str, default="experiments/run1")
    p.add_argument("--val-split", type=float, default=0.1, help="fraction of data to use for validation")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mixed-precision", action="store_true", help="use AMP")
    return p.parse_args()

def build_model(model_name: str, num_classes: int = 2, pretrained: bool = True, freeze_backbone: bool = True):
    model = timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)
    if freeze_backbone:
        # Freeze everything except the head
        for name, p in model.named_parameters():
            if 'head' in name or 'classifier' in name or 'head' in name:
                p.requires_grad = True
            else:
                p.requires_grad = False
    return model

def split_dataset(dataset, val_fraction: float, seed: int = 42):
    n = len(dataset)
    n_val = max(1, int(n * val_fraction))
    n_train = n - n_val
    return random_split(dataset, [n_train, n_val], generator=torch.Generator().manual_seed(seed))

def evaluate(model, device, loader):
    model.eval()
    all_probs = []
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            logits = model(imgs)
            if logits.shape[-1] == 1:
                probs = torch.sigmoid(logits).squeeze().detach().cpu().numpy()
                preds = (probs >= 0.5).astype(int)
            else:
                probs_all = torch.softmax(logits, dim=1)[:, 1]
                probs = probs_all.detach().cpu().numpy()
                preds = (probs >= 0.5).astype(int)
            all_probs.append(probs)
            all_preds.append(preds)
            all_labels.append(labels.detach().cpu().numpy())
    import numpy as np
    y_prob = np.concatenate(all_probs)
    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)
    acc = (y_pred == y_true).mean()
    metrics = {"accuracy": float(acc)}
    if _HAVE_SKLEARN:
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
            metrics["report"] = classification_report(y_true, y_pred, digits=4, output_dict=True)
            metrics["confusion_matrix"] = confusion_matrix(y_true, y_pred).tolist()
        except Exception:
            # ROC AUC can fail on degenerate label sets
            metrics["roc_auc"] = None
    return metrics

def train():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # Dataset & Dataloaders
    train_tf = build_transforms(train=True)
    val_tf = build_transforms(train=False)

    full_dataset = ImageManifestDataset(args.manifest, transform=None)  # transforms per split applied below
    train_ds, val_ds = split_dataset(full_dataset, args.val_split, seed=args.seed)

    # Re-wrap splits to apply transforms (simple approach)
    train_ds.dataset.transform = train_tf
    val_ds.dataset.transform = val_tf

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)

    print(f"Train size: {len(train_ds)}, Val size: {len(val_ds)}")

    # Model
    model = build_model(args.model_name, num_classes=2, pretrained=args.pretrained, freeze_backbone=True)
    model.to(device)

    # Only parameters with requires_grad=True are optimized (the head)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                                  lr=args.lr, weight_decay=args.weight_decay)
    # Simple lr scheduler: reduce on plateau (patience)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=2, factor=0.5, verbose=True)

    criterion = nn.CrossEntropyLoss()

    scaler = torch.cuda.amp.GradScaler() if (args.mixed_precision and torch.cuda.is_available()) else None

    best_val_auc = -1.0
    best_epoch = -1

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        n_samples = 0
        tic = time.time()
        for imgs, labels in train_loader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            if scaler is not None:
                with torch.cuda.amp.autocast():
                    logits = model(imgs)
                    loss = criterion(logits, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(imgs)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()
            epoch_loss += float(loss.item()) * imgs.size(0)
            n_samples += imgs.size(0)

        train_loss = epoch_loss / n_samples
        toc = time.time()
        val_metrics = evaluate(model, device, val_loader)

        # scheduler step with monitored metric if using ReduceLROnPlateau
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(val_metrics.get("roc_auc", val_metrics.get("accuracy", 0.0)))

        print(f"Epoch {epoch:03d} | train_loss: {train_loss:.4f} | val_acc: {val_metrics['accuracy']:.4f} "
              f"| val_auc: {val_metrics.get('roc_auc')} | time: {toc - tic:.1f}s")

        # Save best checkpoint by val_auc if available, else by accuracy
        monitor = val_metrics.get("roc_auc")
        if monitor is None:
            monitor = val_metrics["accuracy"]
        if monitor is not None and monitor > best_val_auc:
            best_val_auc = monitor
            best_epoch = epoch
            ckpt = {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "args": vars(args),
            }
            torch.save(ckpt, os.path.join(args.output_dir, "best_checkpoint.pth"))
            print(f"Saved best checkpoint (epoch {epoch}) with monitor={monitor:.4f}")

    print(f"Training complete. Best epoch: {best_epoch} monitor={best_val_auc:.4f}")
    # Final evaluation on val set (and print classification report if available)
    final_metrics = evaluate(model, device, val_loader)
    print("Final val metrics:", final_metrics)
    if _HAVE_SKLEARN and final_metrics.get("report") is not None:
        import json
        report_json = final_metrics["report"]
        with open(os.path.join(args.output_dir, "val_report.json"), "w") as f:
            json.dump(report_json, f, indent=2)
        print("Saved classification report to val_report.json")

    # -------------------------
    # Problematic images summary
    LOG_FILE = "problematic_images.log"
    try:
        if os.path.exists(LOG_FILE):
            with open(LOG_FILE, "r", encoding="utf-8", errors="ignore") as f:
                lines = [l.strip() for l in f.readlines() if l.strip()]
            total_problematic = len(lines)
            print("\n=== Problematic images summary ===")
            print(f"Total problematic images encountered (logged): {total_problematic}")
            if total_problematic > 0:
                print("First 20 problematic entries (path -> error):")
                for i, ln in enumerate(lines[:20], 1):
                    print(f"{i:02d}. {ln}")
                if total_problematic > 20:
                    print(f"...and {total_problematic - 20} more entries (see {LOG_FILE} for full list)")
            print("==================================\n")
        else:
            print("\nNo problematic images log found (no dummy images used).\n")
    except Exception as e:
        print(f"\nCould not read problematic images log: {e}\n")

if __name__ == "__main__":
    train()
