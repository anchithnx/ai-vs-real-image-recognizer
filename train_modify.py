# src/train.py
# Fine-tuning training script tuned to push accuracy toward 90%+
# Includes: RandAugment (fallback), stronger transforms, label smoothing, TTA, MixUp/CutMix,
# cosine warmup, grad-accum, early-stopping.
#
# Example run:
# python src/train.py --manifest data/manifest_clean.csv --epochs 18 --batch-size 8 \
#   --pretrained --mixed-precision --output-dir experiments/full90_v2 \
#   --model-name vit_base_patch16_224 --unfreeze-last-n 9999 \
#   --lr 3e-5 --lr-backbone 1e-5 --weight-decay 0.05 \
#   --mixup-alpha 0.2 --cutmix-prob 0.5 --accum-steps 2 --warmup-pct 0.1 \
#   --label-smoothing 0.1 --patience 6 --tta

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

from datasets import ImageManifestDataset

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
    p.add_argument("--epochs", type=int, default=18)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--accum-steps", type=int, default=2)
    p.add_argument("--lr", type=float, default=3e-5, help="LR for head / new params")
    p.add_argument("--lr-backbone", type=float, default=1e-5, help="LR for backbone (if unfreezing). default = lr*0.33")
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--model-name", type=str, default="vit_base_patch16_224")
    p.add_argument("--pretrained", action="store_true")
    p.add_argument("--drop-rate", type=float, default=0.3)
    p.add_argument("--output-dir", type=str, default="experiments/full90_v2")
    p.add_argument("--val-split", type=float, default=0.15)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mixed-precision", action="store_true")
    p.add_argument("--unfreeze-last-n", type=int, default=9999)
    p.add_argument("--freeze-embed", action="store_true")
    p.add_argument("--mixup-alpha", type=float, default=0.2)
    p.add_argument("--cutmix-prob", type=float, default=0.5)
    p.add_argument("--warmup-pct", type=float, default=0.1)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--print-every", type=int, default=50)
    p.add_argument("--mixup-only", action="store_true", help="Use MixUp only (disable CutMix)")
    p.add_argument("--label-smoothing", type=float, default=0.1, help="label smoothing for CrossEntropy (0 = disabled)")
    p.add_argument("--tta", action="store_true", help="Run simple TTA (flip) at final evaluation")
    return p.parse_args()

# -------------------------
def default_transforms(train=True):
    # try to use torchvision RandAugment if available (PyTorch >= 1.9)
    tfms = []
    if train:
        try:
            # RandAugment with 2 transforms and magnitude 9 (aggressive but helpful)
            RandAug = transforms.RandAugment if hasattr(transforms, "RandAugment") else None
            if RandAug is not None:
                tfms = [
                    transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
                    transforms.RandomHorizontalFlip(),
                    RandAug(num_ops=2, magnitude=9),
                    transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
                ]
            else:
                tfms = [
                    transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
                    transforms.RandomHorizontalFlip(),
                    transforms.RandomApply([transforms.ColorJitter(0.3,0.3,0.3,0.08)], p=0.8),
                    transforms.RandomApply([transforms.GaussianBlur(3)], p=0.2),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
                ]
        except Exception:
            tfms = [
                transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(0.2,0.2,0.2,0.05),
                transforms.ToTensor(),
                transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
            ]
    else:
        tfms = [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
        ]
    return transforms.Compose(tfms)

# -------------------------
def build_model(name, num_classes=2, pretrained=True, unfreeze_last_n=9999, freeze_embed=True, drop_rate=0.3):
    model = timm.create_model(name, pretrained=pretrained, num_classes=num_classes, drop_rate=drop_rate)
    for p in model.parameters(): p.requires_grad = False

    # unfreeze head
    if hasattr(model, "head"):
        for p in model.head.parameters(): p.requires_grad = True
    elif hasattr(model, "fc"):
        for p in model.fc.parameters(): p.requires_grad = True
    elif hasattr(model, "classifier"):
        for p in model.classifier.parameters(): p.requires_grad = True

    # find blocks
    blocks = None
    if hasattr(model, "blocks"): blocks = model.blocks
    elif hasattr(model, "transformer") and hasattr(model.transformer, "blocks"): blocks = model.transformer.blocks
    elif hasattr(model, "encoder") and hasattr(model.encoder, "layers"): blocks = model.encoder.layers

    if unfreeze_last_n > 0 and blocks is not None:
        n = len(blocks); n_unfreeze = min(unfreeze_last_n, n)
        for blk in blocks[-n_unfreeze:]:
            for p in blk.parameters(): p.requires_grad = True

    if not freeze_embed:
        if hasattr(model, "patch_embed"):
            for p in model.patch_embed.parameters(): p.requires_grad = True
        if hasattr(model, "pos_embed"):
            try:
                if isinstance(model.pos_embed, torch.nn.Parameter): model.pos_embed.requires_grad = True
            except Exception:
                pass

    return model

# -------------------------
def mixup_cutmix_data(x, y, alpha=0.2, cutmix_prob=0.5, mixup_only=False):
    if alpha <= 0: return x, y, y, 1.0
    b = x.size(0); device = x.device
    index = torch.randperm(b).to(device)
    if (not mixup_only) and random.random() < cutmix_prob:
        lam = np.random.beta(alpha, alpha)
        W = x.size(3); H = x.size(2)
        cut_rat = math.sqrt(1.0 - lam)
        cut_w = int(W * cut_rat); cut_h = int(H * cut_rat)
        cx = np.random.randint(W); cy = np.random.randint(H)
        x1 = np.clip(cx - cut_w // 2, 0, W); y1 = np.clip(cy - cut_h // 2, 0, H)
        x2 = np.clip(cx + cut_w // 2, 0, W); y2 = np.clip(cy + cut_h // 2, 0, H)
        x[:, :, y1:y2, x1:x2] = x[index, :, y1:y2, x1:x2]
        lam = 1.0 - ((x2 - x1) * (y2 - y1) / (W * H) + 1e-12)
        return x, y, y[index], lam
    else:
        lam = np.random.beta(alpha, alpha)
        mixed_x = lam * x + (1 - lam) * x[index, :]
        return mixed_x, y, y[index], lam

# -------------------------
def split_dataset(dataset, val_fraction=0.15, seed=42):
    n = len(dataset); n_val = max(1, int(n * val_fraction)); n_train = n - n_val
    return random_split(dataset, [n_train, n_val], generator=torch.Generator().manual_seed(seed))

# -------------------------
def evaluate(model, device, loader, tta=False):
    model.eval()
    all_probs=[]; all_preds=[]; all_labels=[]
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device); labels = labels.to(device)
            if tta:
                # simple TTA: original + horizontal flip
                imgs_flip = torch.flip(imgs, dims=[3])
                logits1 = model(imgs)
                logits2 = model(imgs_flip)
                if logits1.ndim == 1 or logits1.shape[-1] == 1:
                    p1 = torch.sigmoid(logits1).detach().cpu().numpy()
                    p2 = torch.sigmoid(logits2).detach().cpu().numpy()
                else:
                    p1 = torch.softmax(logits1, dim=1)[:,1].detach().cpu().numpy()
                    p2 = torch.softmax(logits2, dim=1)[:,1].detach().cpu().numpy()
                probs = 0.5*(p1 + p2)
                preds = (probs >= 0.5).astype(int)
            else:
                logits = model(imgs)
                if logits.ndim == 1 or logits.shape[-1] == 1:
                    probs = torch.sigmoid(logits).squeeze().detach().cpu().numpy()
                    preds = (probs >= 0.5).astype(int)
                else:
                    probs_all = torch.softmax(logits, dim=1)[:, 1]
                    probs = probs_all.detach().cpu().numpy()
                    preds = (probs >= 0.5).astype(int)
            all_probs.append(probs); all_preds.append(preds); all_labels.append(labels.detach().cpu().numpy())

    if len(all_probs)==0:
        return {"accuracy":0.0}
    y_prob = np.concatenate(all_probs); y_pred = np.concatenate(all_preds); y_true = np.concatenate(all_labels)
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
    print("Device:", device)
    print("Recommended starting batch-size:", args.batch_size, "accum-steps:", args.accum_steps)

    # transforms
    train_tf = default_transforms(train=True)
    val_tf = default_transforms(train=False)

    # dataset
    full_ds = ImageManifestDataset(args.manifest, transform=None)
    train_ds, val_ds = split_dataset(full_ds, args.val_split, seed=args.seed)
    train_ds.dataset.transform = train_tf; val_ds.dataset.transform = val_tf

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    print(f"Train size: {len(train_ds)}, Val size: {len(val_ds)}")

    model = build_model(args.model_name, num_classes=2, pretrained=args.pretrained, unfreeze_last_n=args.unfreeze_last_n, freeze_embed=args.freeze_embed, drop_rate=args.drop_rate)
    model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model {args.model_name}: total params {total_params:,}, trainable {trainable_params:,}")

    # param groups
    backbone_params=[]; head_params=[]
    for name,p in model.named_parameters():
        if p.requires_grad:
            if any(k in name.lower() for k in ("head","classifier","fc")) and ("patch_embed" not in name.lower()):
                head_params.append(p)
            else:
                backbone_params.append(p)
    if len(backbone_params)==0:
        param_groups=[{"params": head_params, "lr": args.lr}]
    else:
        lr_back = args.lr_backbone if args.lr_backbone is not None else args.lr * 0.33
        param_groups=[{"params": backbone_params, "lr": lr_back},{"params": head_params, "lr": args.lr}]
        print(f"LRs -> backbone: {lr_back:.1e}, head: {args.lr:.1e}")

    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=args.weight_decay)

    # scheduler (warmup -> cosine)
    steps_per_epoch = math.ceil(len(train_loader)/1.0)
    total_steps = int(math.ceil(steps_per_epoch * args.epochs / max(1, args.accum_steps)))
    warmup_steps = max(1, int(args.warmup_pct * total_steps))
    print(f"Total steps approx: {total_steps}, warmup_steps: {warmup_steps}")
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # criterion
    if args.label_smoothing and args.label_smoothing > 0:
        criterion = nn.CrossEntropyLoss(label_smoothing=float(args.label_smoothing))
    else:
        criterion = nn.CrossEntropyLoss()

    scaler = torch.cuda.amp.GradScaler(enabled=(args.mixed_precision and torch.cuda.is_available()))

    best_val = -999.0; best_epoch = -1; epochs_no_improve = 0; global_step = 0

    for epoch in range(1, args.epochs+1):
        model.train()
        epoch_loss=0.0; n_samples=0; tic=time.time()
        for step, (imgs, labels) in enumerate(train_loader):
            imgs = imgs.to(device); labels = labels.to(device)
            if args.mixup_alpha > 0:
                imgs_m, y_a, y_b, lam = mixup_cutmix_data(imgs, labels, alpha=args.mixup_alpha, cutmix_prob=args.cutmix_prob, mixup_only=args.mixup_only)
            else:
                imgs_m, y_a, y_b, lam = imgs, labels, labels, 1.0

            if scaler.is_enabled():
                with torch.amp.autocast(device_type="cuda" if torch.cuda.is_available() else "cpu"):
                    logits = model(imgs_m)
                    if logits.ndim == 1 or logits.shape[-1] == 1:
                        logits = logits.view(-1)
                        loss = lam * nn.functional.binary_cross_entropy_with_logits(logits, y_a.float()) + (1-lam) * nn.functional.binary_cross_entropy_with_logits(logits, y_b.float())
                    else:
                        loss = lam * criterion(logits, y_a) + (1-lam) * criterion(logits, y_b)
                    loss = loss / args.accum_steps
                scaler.scale(loss).backward()
                if (step + 1) % args.accum_steps == 0:
                    scaler.step(optimizer); scaler.update(); scheduler.step(); optimizer.zero_grad(); global_step += 1
            else:
                logits = model(imgs_m)
                if logits.ndim == 1 or logits.shape[-1] == 1:
                    logits = logits.view(-1)
                    loss = lam * nn.functional.binary_cross_entropy_with_logits(logits, y_a.float()) + (1-lam) * nn.functional.binary_cross_entropy_with_logits(logits, y_b.float())
                else:
                    loss = lam * criterion(logits, y_a) + (1-lam) * criterion(logits, y_b)
                loss = loss / args.accum_steps
                loss.backward()
                if (step + 1) % args.accum_steps == 0:
                    optimizer.step(); scheduler.step(); optimizer.zero_grad(); global_step += 1

            epoch_loss += float(loss.item()) * imgs.size(0) * args.accum_steps
            n_samples += imgs.size(0)

            if (step + 1) % args.print_every == 0:
                print(f"[Epoch {epoch}/{args.epochs}] step {step+1}/{len(train_loader)} avg_loss={epoch_loss / max(1,n_samples):.5f}")

        train_loss = epoch_loss / max(1, n_samples)
        toc=time.time()
        val_metrics = evaluate(model, device, val_loader, tta=False)
        monitor = val_metrics.get("roc_auc") if val_metrics.get("roc_auc") is not None else val_metrics.get("accuracy", 0.0)

        print(f"Epoch {epoch:03d} | train_loss: {train_loss:.5f} | val_acc: {val_metrics['accuracy']:.4f} | val_auc: {val_metrics.get('roc_auc')} | time: {toc-tic:.1f}s")

        if monitor is not None and monitor > best_val:
            best_val = monitor; best_epoch = epoch; epochs_no_improve = 0
            ckpt = {"epoch": epoch, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(), "args": vars(args)}
            torch.save(ckpt, os.path.join(args.output_dir, "best_checkpoint.pth"))
            print(f"Saved best checkpoint (epoch {epoch}) monitor={monitor:.4f}")
        else:
            epochs_no_improve += 1
            print(f"No improvement for {epochs_no_improve} epoch(s). Best={best_val}")

        if epochs_no_improve >= args.patience:
            print(f"Early stopping (no improvement for {args.patience} epochs).")
            break

    print(f"Training complete. Best epoch: {best_epoch} monitor={best_val:.4f}")

    # final evaluation: standard + optional TTA
    final_standard = evaluate(model, device, val_loader, tta=False)
    print("Final (no TTA) val metrics:", final_standard)

    if args.tta:
        final_tta = evaluate(model, device, val_loader, tta=True)
        print("Final (TTA) val metrics:", final_tta)
        # choose better for report
        report_metrics = final_tta if final_tta.get("accuracy",0) >= final_standard.get("accuracy",0) else final_standard
    else:
        report_metrics = final_standard

    if _HAVE_SKLEARN and report_metrics.get("report") is not None:
        with open(os.path.join(args.output_dir, "val_report.json"), "w") as f:
            json.dump(report_metrics["report"], f, indent=2)
        print("Saved classification report to val_report.json")

if __name__ == "__main__":
    main()
