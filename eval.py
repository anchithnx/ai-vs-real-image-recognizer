# src/eval_plots.py
"""
Load a checkpoint and produce:
 - val_preds.json (y_true, y_pred, y_prob, classification_report)
 - confusion_matrix.png
 - roc_curve.png
 - calibration.png

Usage examples:
python src/eval_plots.py --checkpoint experiments/run_full_ft/best_checkpoint.pth --manifest data1/manifest.csv --output-dir experiments/run_full_ft/eval
"""

import argparse
import os
import json
import numpy as np
import torch
import torch.nn as nn
import timm

# import your dataset utilities (same as training script)
from datasets import ImageManifestDataset, build_transforms

# metrics & plotting
try:
    from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
    from sklearn.calibration import calibration_curve
    _HAVE_SKLEARN = True
except Exception:
    _HAVE_SKLEARN = False

try:
    import matplotlib.pyplot as plt
    _HAVE_MPL = True
except Exception:
    _HAVE_MPL = False

# -------------------------
def split_dataset(dataset, val_fraction: float, seed: int = 42):
    n = len(dataset)
    n_val = max(1, int(n * val_fraction))
    n_train = n - n_val
    from torch.utils.data import random_split
    return random_split(dataset, [n_train, n_val], generator=torch.Generator().manual_seed(seed))

# reuse model builder from your train script (minimal version)
def build_model(model_name: str, num_classes: int = 2, pretrained: bool = False,
                unfreeze_last_n: int = 0, freeze_embed: bool = True, drop_rate: float = 0.3):
    model = timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes, drop_rate=drop_rate)
    # keep parameter freezing behavior similar to training (not necessary for eval, but harmless)
    for p in model.parameters():
        p.requires_grad = False
    # ensure head exists
    if hasattr(model, "head"):
        for p in model.head.parameters():
            p.requires_grad = True
    elif hasattr(model, "fc"):
        for p in model.fc.parameters():
            p.requires_grad = True
    elif hasattr(model, "classifier"):
        for p in model.classifier.parameters():
            p.requires_grad = True
    # unfreeze last n blocks if requested (not required for eval)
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
    if not freeze_embed:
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

# -------------------------
def get_preds_probs(model, device, loader):
    model.eval()
    ys = []
    yps = []
    yprobs = []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            logits = model(imgs)
            if logits.ndim == 1 or logits.shape[-1] == 1:
                logits = logits.view(-1)
                probs = torch.sigmoid(logits).detach().cpu().numpy()
                preds = (probs >= 0.5).astype(int)
            else:
                probs_all = torch.softmax(logits, dim=1)[:, 1]
                probs = probs_all.detach().cpu().numpy()
                preds = (probs >= 0.5).astype(int)
            yprobs.append(probs)
            yps.append(preds)
            ys.append(labels.detach().cpu().numpy())
    if len(yprobs) == 0:
        return np.array([]), np.array([]), np.array([])
    y_true = np.concatenate(ys)
    y_pred = np.concatenate(yps)
    y_prob = np.concatenate(yprobs)
    return y_true, y_pred, y_prob

# -------------------------
def save_confusion_matrix_plot(y_true, y_pred, out_path):
    if not _HAVE_MPL or not _HAVE_SKLEARN:
        print("Skipping confusion matrix plot: matplotlib or scikit-learn not available.")
        return
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5,4))
    im = ax.imshow(cm, interpolation='nearest')
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks([0,1])
    ax.set_yticks([0,1])
    ax.set_title("Confusion Matrix")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i,j] > cm.max()/2 else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

def save_roc_plot(y_true, y_prob, out_path):
    if not _HAVE_MPL or not _HAVE_SKLEARN:
        print("Skipping ROC plot: matplotlib or scikit-learn not available.")
        return
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(5,5))
    ax.plot(fpr, tpr, label=f'AUC = {roc_auc:.4f}')
    ax.plot([0,1],[0,1], '--', linewidth=1)
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curve')
    ax.legend(loc='lower right')
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

def save_calibration_plot(y_true, y_prob, out_path, n_bins=10):
    if not _HAVE_MPL or not _HAVE_SKLEARN:
        print("Skipping calibration plot: matplotlib or scikit-learn not available.")
        return
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy='uniform')
    fig, ax = plt.subplots(figsize=(5,5))
    ax.plot(prob_pred, prob_true, marker='o', label='Calibration')
    ax.plot([0,1], [0,1], '--', label='Perfectly calibrated')
    ax.set_xlabel('Mean predicted probability')
    ax.set_ylabel('Fraction of positives')
    ax.set_title('Reliability diagram (Calibration)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

# -------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, help="Path to saved checkpoint .pth")
    p.add_argument("--manifest", required=True, help="CSV manifest used by ImageManifestDataset (images + labels)")
    p.add_argument("--output-dir", default="eval_out", help="Where to save plots & json")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    p.add_argument("--threshold", type=float, default=0.5, help="Threshold for turning probs -> preds")
    args = p.parse_args()

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    print("Device:", device)

    # load checkpoint
    ckpt = torch.load(args.checkpoint, map_location=device)
    ckpt_args = {}
    if isinstance(ckpt, dict) and "args" in ckpt:
        ckpt_args = ckpt.get("args", {})
        print("Found args in checkpoint. Reconstructing model from saved args where possible.")
    else:
        print("No 'args' in checkpoint. You must supply model-name manually in the script or modify it.")

    # get model-name, drop_rate, freeze_embed, etc from checkpoint args when available
    model_name = ckpt_args.get("model_name", ckpt_args.get("model-name", "vit_base_patch16_224"))
    drop_rate = float(ckpt_args.get("drop_rate", ckpt_args.get("drop-rate", 0.3)))
    freeze_embed = bool(ckpt_args.get("freeze_embed", ckpt_args.get("freeze-embed", False)))
    unfreeze_last_n = int(ckpt_args.get("unfreeze_last_n", ckpt_args.get("unfreeze-last-n", 0)))
    num_classes = int(ckpt_args.get("num_classes", 2)) if "num_classes" in ckpt_args else 2

    print(f"Model name: {model_name}, drop_rate: {drop_rate}, unfreeze_last_n: {unfreeze_last_n}, freeze_embed: {freeze_embed}")

    model = build_model(model_name, num_classes=num_classes, pretrained=False,
                        unfreeze_last_n=unfreeze_last_n, freeze_embed=freeze_embed, drop_rate=drop_rate)
    # load weights
    state = ckpt.get("model_state", ckpt if not isinstance(ckpt, dict) else ckpt.get("model_state", None))
    if state is None:
        raise RuntimeError("Could not find 'model_state' key in checkpoint. Make sure the checkpoint is from your training script.")
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    # dataset & loaders
    full_dataset = ImageManifestDataset(args.manifest, transform=None)

    # If checkpoint has val_split & seed, reuse same split; otherwise use entire manifest as 'val'
    val_split = float(ckpt_args.get("val_split", ckpt_args.get("val-split", 0.15)))
    seed = int(ckpt_args.get("seed", 42))
    print(f"Using val_split={val_split}, seed={seed} to create validation set from manifest.")
    train_ds, val_ds = split_dataset(full_dataset, val_split, seed=seed)
    # assign transforms (use same build_transforms as training)
    val_ds.dataset.transform = build_transforms(train=False)

    from torch.utils.data import DataLoader
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)

    print(f"Validation set size: {len(val_ds)}")

    # predictions
    y_true, y_pred, y_prob = get_preds_probs(model, device, val_loader)

    os.makedirs(args.output_dir, exist_ok=True)
    out_json = {
        "y_true": y_true.tolist(),
        "y_pred": y_pred.tolist(),
        "y_prob": y_prob.tolist()
    }

    if _HAVE_SKLEARN:
        try:
            out_json["classification_report"] = classification_report(y_true, y_pred, digits=4, output_dict=True)
        except Exception as e:
            out_json["classification_report"] = None
            print("Could not compute classification_report:", e)

    with open(os.path.join(args.output_dir, "val_preds.json"), "w") as f:
        json.dump(out_json, f, indent=2)
    print("Saved val_preds.json")

    # Save plots
    cm_path = os.path.join(args.output_dir, "confusion_matrix.png")
    roc_path = os.path.join(args.output_dir, "roc_curve.png")
    calib_path = os.path.join(args.output_dir, "calibration.png")

    save_confusion_matrix_plot(y_true, y_pred, cm_path)
    save_roc_plot(y_true, y_prob, roc_path)
    save_calibration_plot(y_true, y_prob, calib_path)

    print("Saved plots to", args.output_dir)
    print("Done.")

if __name__ == "__main__":
    main()
