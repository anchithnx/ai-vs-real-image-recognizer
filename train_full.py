# src/train.py
# Full fine-tuning training script with MixUp/CutMix, cosine warmup, grad-accum,
# and other regularizations aimed at reaching 90%+ accuracy.
#
# Example:
# python src/train.py --manifest data/manifest_clean.csv --epochs 25 --batch-size 8 \
#   --pretrained --mixed-precision --output-dir experiments/full90 \
#   --model-name vit_base_patch16_224 --unfreeze-last-n 9999 \
#   --lr 5e-5 --lr-backbone 2e-5 --weight-decay 0.05 \
#   --mixup-alpha 0.3 --cutmix-prob 0.5 --accum-steps 2 --warmup-pct 0.1 --patience 5

import argparse
import os
import random
import time
import math
from pathlib import Path
import json

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
import timm

from datasets import ImageManifestDataset, build_transforms

# optional sklearn
try:
    from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix
    _HAVE_SKLEARN = True
except Exception:
    _HAVE_SKLEARN = False

# -------------------------
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=str, default="data/manifest_clean.csv", help="CSV manifest listing images and labels")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--accum-steps", type=int, default=1, help="Gradient accumulation steps")
    p.add_argument("--lr", type=float, default=5e-5, help="LR for head/new params")
    p.add_argument("--lr-backbone", type=float, default=None, help="LR for backbone (if unfreezing). default = lr*0.1")
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--model-name", type=str, default="vit_base_patch16_224", help="timm model name")
    p.add_argument("--pretrained", action="store_true", help="load pretrained weights from timm")
    p.add_argument("--drop-rate", type=float, default=0.3, help="dropout rate passed to timm model constructor")
    p.add_argument("--output-dir", type=str, default="experiments/run_full")
    p.add_argument("--val-split", type=float, default=0.15)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mixed-precision", action="store_true", help="use AMP")
    p.add_argument("--unfreeze-last-n", type=int, default=9999, help="Number of last transformer blocks to unfreeze (9999 -> all)")
    p.add_argument("--freeze-embed", action="store_true", help="Keep patch embedding frozen even if unfreezing blocks")
    p.add_argument("--mixup-alpha", type=float, default=0.3, help="MixUp alpha (0 to disable)")
    p.add_argument("--cutmix-prob", type=float, default=0.5, help="Probability to use CutMix instead of MixUp")
    p.add_argument("--warmup-pct", type=float, default=0.1, help="Fraction of total steps used for linear warmup")
    p.add_argument("--patience", type=int, default=5, help="Early stopping patience (epochs)")
    p.add_argument("--print-every", type=int, default=50, help="print training status every N steps")
    return p.parse_args()

# -------------------------
def build_model(model_name: str, num_classes: int = 2, pretrained: bool = True,
                unfreeze_last_n: int = 0, freeze_embed: bool = True, drop_rate: float = 0.3):
    model = timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes, drop_rate=drop_rate)

    # Freeze everything first
    for p in model.parameters():
        p.requires_grad = False

    # Unfreeze classifier head
    if hasattr(model, "head"):
        for p in model.head.parameters():
            p.requires_grad = True
    elif hasattr(model, "fc"):
        for p in model.fc.parameters():
            p.requires_grad = True
    elif hasattr(model, "classifier"):
        for p in model.classifier.parameters():
            p.requires_grad = True

    # Find blocks container
    blocks = None
    if hasattr(model, "blocks"):
        blocks = model.blocks
    elif hasattr(model, "transformer") and hasattr(model.transformer, "blocks"):
        blocks = model.transformer.blocks
    elif hasattr(model, "encoder") and hasattr(model.encoder, "layers"):
        blocks = model.encoder.layers

    if unfreeze_last_n > 0 and blocks is not None:
        n = len(blocks)
        n_unfreeze = min(unfreeze_last_n, n)
        for blk in blocks[-n_unfreeze:]:
            for p in blk.parameters():
                p.requires_grad = True

    # Optionally unfreeze embeddings if requested
    if not freeze_embed:
        if hasattr(model, "patch_embed"):
            for p in model.patch_embed.parameters():
                p.requires_grad = True
        # positional embedding might be a parameter
        if hasattr(model, "pos_embed"):
            try:
                if isinstance(model.pos_embed, torch.nn.Parameter):
                    model.pos_embed.requires_grad = True
            except Exception:
                pass

    return model

# -------------------------
def mixup_cutmix_data(x, y, alpha=0.3, cutmix_prob=0.5):
    """
    Return (x_mixed, y_a, y_b, lam)
    If cutmix applied, lam is area fraction for y_a
    """
    if alpha <= 0:
        return x, y, y, 1.0

    batch_size = x.size(0)
    device = x.device
    index = torch.randperm(batch_size).to(device)
    # decide cutmix or mixup
    if random.random() < cutmix_prob:
        lam = np.random.beta(alpha, alpha)
        W = x.size(3); H = x.size(2)
        cut_rat = math.sqrt(1.0 - lam)
        cut_w = int(W * cut_rat)
        cut_h = int(H * cut_rat)
        # uniform center
        cx = np.random.randint(W)
        cy = np.random.randint(H)
        x1 = np.clip(cx - cut_w // 2, 0, W)
        y1 = np.clip(cy - cut_h // 2, 0, H)
        x2 = np.clip(cx + cut_w // 2, 0, W)
        y2 = np.clip(cy + cut_h // 2, 0, H)
        x[:, :, y1:y2, x1:x2] = x[index, :, y1:y2, x1:x2]
        lam = 1.0 - ((x2 - x1) * (y2 - y1) / (W * H) + 1e-12)
        return x, y, y[index], lam
    else:
        lam = np.random.beta(alpha, alpha)
        mixed_x = lam * x + (1 - lam) * x[index, :]
        return mixed_x, y, y[index], lam

# -------------------------
def split_dataset(dataset, val_fraction: float, seed: int = 42):
    n = len(dataset)
    n_val = max(1, int(n * val_fraction))
    n_train = n - n_val
    return random_split(dataset, [n_train, n_val], generator=torch.Generator().manual_seed(seed))

# -------------------------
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
            if logits.ndim == 1 or logits.shape[-1] == 1:
                probs = torch.sigmoid(logits).squeeze().detach().cpu().numpy()
                preds = (probs >= 0.5).astype(int)
                if preds.ndim == 0:
                    preds = np.array([int(preds)])
            else:
                probs_all = torch.softmax(logits, dim=1)[:, 1]
                probs = probs_all.detach().cpu().numpy()
                preds = (probs >= 0.5).astype(int)
            all_probs.append(probs)
            all_preds.append(preds)
            all_labels.append(labels.detach().cpu().numpy())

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

# -------------------------
def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # build transforms
    train_tf = build_transforms(train=True)
    val_tf = build_transforms(train=False)

    # dataset
    full_dataset = ImageManifestDataset(args.manifest, transform=None)
    train_ds, val_ds = split_dataset(full_dataset, args.val_split, seed=args.seed)
    # assign transforms
    train_ds.dataset.transform = train_tf
    val_ds.dataset.transform = val_tf

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)

    print(f"Train size: {len(train_ds)}, Val size: {len(val_ds)}")

    # model
    model = build_model(args.model_name, num_classes=2, pretrained=args.pretrained,
                        unfreeze_last_n=args.unfreeze_last_n, freeze_embed=args.freeze_embed,
                        drop_rate=args.drop_rate)
    model.to(device)

    # count params
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {args.model_name} | total params: {total_params:,} | trainable params: {trainable_params:,}")

    # param groups
    backbone_params = []
    head_params = []
    for name, p in model.named_parameters():
        if p.requires_grad:
            if any(k in name.lower() for k in ("head", "classifier", "fc")) and ("patch_embed" not in name.lower()):
                head_params.append(p)
            else:
                backbone_params.append(p)

    if len(backbone_params) == 0:
        param_groups = [{"params": head_params, "lr": args.lr}]
        print("Linear probing (only head).")
    else:
        lr_back = args.lr_backbone if args.lr_backbone is not None else args.lr * 0.1
        param_groups = [
            {"params": backbone_params, "lr": lr_back},
            {"params": head_params, "lr": args.lr},
        ]
        print(f"Using lr for backbone: {lr_back:.2e}, head: {args.lr:.2e}")

    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=args.weight_decay)

    # scheduler: linear warmup -> cosine decay via LambdaLR
    total_steps = int(math.ceil(len(train_loader) * args.epochs / max(1, args.accum_steps)))
    warmup_steps = max(1, int(args.warmup_pct * total_steps))
    print(f"Total optimization steps (approx): {total_steps}, warmup_steps: {warmup_steps}")

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    criterion = nn.CrossEntropyLoss()

    scaler = torch.cuda.amp.GradScaler(enabled=(args.mixed_precision and torch.cuda.is_available()))

    best_val = -999.0
    best_epoch = -1
    epochs_no_improve = 0
    global_step = 0

    # training loop
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        n_samples = 0
        tic = time.time()

        for step, (imgs, labels) in enumerate(train_loader):
            imgs = imgs.to(device)
            labels = labels.to(device)
            # apply mixup / cutmix
            if args.mixup_alpha > 0:
                imgs_m, y_a, y_b, lam = mixup_cutmix_data(imgs, labels, alpha=args.mixup_alpha, cutmix_prob=args.cutmix_prob)
            else:
                imgs_m, y_a, y_b, lam = imgs, labels, labels, 1.0

            optimizer.zero_grad() if args.accum_steps == 1 and scaler.is_enabled() else None

            if scaler.is_enabled():
                with torch.amp.autocast(device_type="cuda" if torch.cuda.is_available() else "cpu"):
                    logits = model(imgs_m)
                    if logits.ndim == 1 or logits.shape[-1] == 1:
                        # single-logit head
                        logits = logits.view(-1)
                        loss = lam * nn.functional.binary_cross_entropy_with_logits(logits, y_a.float()) + \
                               (1 - lam) * nn.functional.binary_cross_entropy_with_logits(logits, y_b.float())
                    else:
                        loss = lam * criterion(logits, y_a) + (1 - lam) * criterion(logits, y_b)
                loss = loss / args.accum_steps
                scaler.scale(loss).backward()
                if (step + 1) % args.accum_steps == 0:
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1
            else:
                logits = model(imgs_m)
                if logits.ndim == 1 or logits.shape[-1] == 1:
                    logits = logits.view(-1)
                    loss = lam * nn.functional.binary_cross_entropy_with_logits(logits, y_a.float()) + \
                           (1 - lam) * nn.functional.binary_cross_entropy_with_logits(logits, y_b.float())
                else:
                    loss = lam * criterion(logits, y_a) + (1 - lam) * criterion(logits, y_b)
                loss = loss / args.accum_steps
                loss.backward()
                if (step + 1) % args.accum_steps == 0:
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1

            epoch_loss += float(loss.item()) * imgs.size(0) * args.accum_steps  # scale back
            n_samples += imgs.size(0)

            if (step + 1) % args.print_every == 0:
                print(f"[Epoch {epoch}/{args.epochs}] step {step+1}/{len(train_loader)} loss={epoch_loss / max(1, n_samples):.5f}")

        train_loss = epoch_loss / max(1, n_samples)
        toc = time.time()
        # evaluate
        val_metrics = evaluate(model, device, val_loader)

        # choose monitor
        monitor = val_metrics.get("roc_auc")
        if monitor is None:
            monitor = val_metrics.get("accuracy", 0.0)

        print(f"Epoch {epoch:03d} | train_loss: {train_loss:.5f} | val_acc: {val_metrics['accuracy']:.4f} "
              f"| val_auc: {val_metrics.get('roc_auc')} | time: {toc - tic:.1f}s")

        # early stopping & checkpoint
        if monitor is not None and monitor > best_val:
            best_val = monitor
            best_epoch = epoch
            epochs_no_improve = 0
            ckpt = {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "args": vars(args),
            }
            torch.save(ckpt, os.path.join(args.output_dir, "best_checkpoint.pth"))
            print(f"Saved best checkpoint (epoch {epoch}) with monitor={monitor:.4f}")
        else:
            epochs_no_improve += 1
            print(f"No improvement for {epochs_no_improve} epoch(s). Best={best_val}")

        if epochs_no_improve >= args.patience:
            print(f"Early stopping triggered (no improvement for {args.patience} epochs).")
            break

    print(f"Training complete. Best epoch: {best_epoch} monitor={best_val:.4f}")
    # final eval
    final_metrics = evaluate(model, device, val_loader)
    print("Final val metrics:", final_metrics)
    if _HAVE_SKLEARN and final_metrics.get("report") is not None:
        with open(os.path.join(args.output_dir, "val_report.json"), "w") as f:
            json.dump(final_metrics["report"], f, indent=2)
        print("Saved classification report to val_report.json")

if __name__ == "__main__":
    main()
