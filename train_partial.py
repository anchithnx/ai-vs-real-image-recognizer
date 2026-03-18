# src/train.py
# Partial fine-tuning training script for ViT: unfreeze last N transformer blocks + head.
# Usage example (partial fine-tune last 4 blocks):
# python src/train.py --manifest data/manifest_clean.csv --epochs 10 --batch-size 32 \
#     --pretrained --mixed-precision --output-dir experiments/run2 \
#     --model-name vit_base_patch16_224 --unfreeze-last-n 4 --lr 1e-4 --lr-backbone 1e-5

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
    p.add_argument("--lr", type=float, default=1e-3, help="LR for head when linear-probing / default LR for new params")
    p.add_argument("--lr-backbone", type=float, default=None, help="LR for backbone (if unfreezing). Default lr*0.1 if not set")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--model-name", type=str, default="vit_base_patch16_224", help="timm model name")
    p.add_argument("--pretrained", action="store_true", help="load pretrained weights from timm")
    p.add_argument("--output-dir", type=str, default="experiments/run1")
    p.add_argument("--val-split", type=float, default=0.1, help="fraction of data to use for validation")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mixed-precision", action="store_true", help="use AMP")
    p.add_argument("--unfreeze-last-n", type=int, default=0, help="Number of last transformer blocks to unfreeze (0 = only head)")
    p.add_argument("--freeze-embed", action="store_true", help="Keep patch embedding frozen even if unfreezing blocks")
    return p.parse_args()

def build_model(model_name: str, num_classes: int = 2, pretrained: bool = True,
                unfreeze_last_n: int = 0, freeze_embed: bool = True):
    """
    Create timm model and set requires_grad according to unfreeze_last_n.
    If unfreeze_last_n == 0 -> freeze backbone, only head will be trainable (linear probe).
    If >0 -> unfreeze last N transformer blocks + classifier head.
    Works for common timm ViT implementations that expose 'blocks' or 'transformer.blocks'.
    """
    model = timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)

    # By default freeze everything first
    for p in model.parameters():
        p.requires_grad = False

    # Unfreeze classifier / head
    head_unfrozen = False
    if hasattr(model, "head"):
        for p in model.head.parameters():
            p.requires_grad = True
        head_unfrozen = True
    elif hasattr(model, "fc"):
        for p in model.fc.parameters():
            p.requires_grad = True
        head_unfrozen = True
    elif hasattr(model, "classifier"):
        for p in model.classifier.parameters():
            p.requires_grad = True
        head_unfrozen = True

    # Identify transformer blocks container
    blocks = None
    if hasattr(model, "blocks"):
        blocks = model.blocks
    elif hasattr(model, "transformer") and hasattr(model.transformer, "blocks"):
        blocks = model.transformer.blocks
    elif hasattr(model, "encoder") and hasattr(model.encoder, "layers"):
        # some implementations differ
        blocks = model.encoder.layers

    if unfreeze_last_n > 0 and blocks is not None:
        n = len(blocks)
        n_unfreeze = min(unfreeze_last_n, n)
        # unfreeze last n_unfreeze blocks
        for blk in blocks[-n_unfreeze:]:
            for p in blk.parameters():
                p.requires_grad = True
    else:
        # nothing to unfreeze in backbone (or unfreeze_last_n==0)
        pass

    # Optionally keep embedding frozen even if unfreezing blocks
    if not freeze_embed:
        # try unfreezing patch embedding / positional embedding if exist
        if hasattr(model, "patch_embed"):
            for p in model.patch_embed.parameters():
                p.requires_grad = True
        if hasattr(model, "pos_embed"):
            try:
                if isinstance(model.pos_embed, torch.nn.Parameter):
                    model.pos_embed.requires_grad = True
            except Exception:
                pass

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
    if len(all_probs) == 0:
        return {"accuracy": 0.0}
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
            metrics["roc_auc"] = None
    return metrics

def train():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # Dataset & Dataloaders
    train_tf = build_transforms(train=True)
    val_tf = build_transforms(train=False)

    full_dataset = ImageManifestDataset(args.manifest, transform=None)  # transforms applied below
    train_ds, val_ds = split_dataset(full_dataset, args.val_split, seed=args.seed)

    train_ds.dataset.transform = train_tf
    val_ds.dataset.transform = val_tf

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)

    print(f"Train size: {len(train_ds)}, Val size: {len(val_ds)}")

    # Model
    model = build_model(args.model_name, num_classes=2, pretrained=args.pretrained,
                        unfreeze_last_n=args.unfreeze_last_n, freeze_embed=args.freeze_embed)
    model.to(device)

    # Count trainable parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {args.model_name} | total params: {total_params:,} | trainable params: {trainable_params:,}")

    # Create parameter groups: backbone (if any trainable) and head
    backbone_params = []
    head_params = []
    for name, p in model.named_parameters():
        if p.requires_grad:
            # Heuristic: treat typical head names as head; else backbone
            if any(k in name.lower() for k in ("head", "classifier", "fc", "norm")) and ("patch_embed" not in name.lower()):
                head_params.append(p)
            else:
                backbone_params.append(p)

    # If backbone_params empty, we are linear probing; put all in head
    if len(backbone_params) == 0:
        param_groups = [{"params": head_params, "lr": args.lr}]
    else:
        lr_back = args.lr_backbone if args.lr_backbone is not None else args.lr * 0.1
        param_groups = [
            {"params": backbone_params, "lr": lr_back},
            {"params": head_params, "lr": args.lr},
        ]
        print(f"Using lr for backbone: {lr_back:.2e}, head: {args.lr:.2e}")

    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=2, factor=0.5, verbose=True)

    criterion = nn.CrossEntropyLoss()

    scaler = torch.cuda.amp.GradScaler(enabled=(args.mixed_precision and torch.cuda.is_available()))

    best_val_metric = -1.0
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
            if scaler.is_enabled():
                with torch.amp.autocast(device_type="cuda" if torch.cuda.is_available() else "cpu"):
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

        train_loss = epoch_loss / n_samples if n_samples > 0 else 0.0
        toc = time.time()
        val_metrics = evaluate(model, device, val_loader)

        # scheduler step for ReduceLROnPlateau
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(val_metrics.get("roc_auc", val_metrics.get("accuracy", 0.0)))

        print(f"Epoch {epoch:03d} | train_loss: {train_loss:.4f} | val_acc: {val_metrics['accuracy']:.4f} "
              f"| val_auc: {val_metrics.get('roc_auc')} | time: {toc - tic:.1f}s")

        # Save best checkpoint by val_auc if available, else by accuracy
        monitor = val_metrics.get("roc_auc")
        if monitor is None:
            monitor = val_metrics["accuracy"]
        if monitor is not None and monitor > best_val_metric:
            best_val_metric = monitor
            best_epoch = epoch
            ckpt = {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "args": vars(args),
            }
            torch.save(ckpt, os.path.join(args.output_dir, "best_checkpoint.pth"))
            print(f"Saved best checkpoint (epoch {epoch}) with monitor={monitor:.4f}")

    print(f"Training complete. Best epoch: {best_epoch} monitor={best_val_metric:.4f}")
    final_metrics = evaluate(model, device, val_loader)
    print("Final val metrics:", final_metrics)
    if _HAVE_SKLEARN and final_metrics.get("report") is not None:
        import json
        report_json = final_metrics["report"]
        with open(os.path.join(args.output_dir, "val_report.json"), "w") as f:
            json.dump(report_json, f, indent=2)
        print("Saved classification report to val_report.json")

if __name__ == "__main__":
    train()
