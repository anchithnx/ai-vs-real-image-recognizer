# backend/server.py
"""
Flask server that:
- Loads a ViT model checkpoint (auto-finds common locations).
- Produces/serves val_preds.json by running model over a manifest if needed.
- Generates base ROC & confusion matrix plots.
- Serves /predict for single-image inference and per-sample plots.
- Serves /plot/<file> and /metrics endpoints.
"""

import os
import time
import uuid
import json
from pathlib import Path
from functools import lru_cache

from PIL import Image
from io import BytesIO

from flask import Flask, request, jsonify, send_from_directory

import torch
import torch.nn.functional as F
from torchvision import transforms
import timm

# plotting
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, confusion_matrix, classification_report

# ---------------- CONFIG ----------------
THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = THIS_FILE.parents[1]   # one level up from backend/
WEB_DIR = PROJECT_ROOT / "web"
STATIC_PLOT_DIR = WEB_DIR / "static" / "plot"
STATIC_PLOT_DIR.mkdir(parents=True, exist_ok=True)

# Candidates (adjust if your structure differs)
CANDIDATE_CKPTS = [
    PROJECT_ROOT / "experiments" / "run_full_ft" / "best_checkpoint.pth",
    PROJECT_ROOT / "backend" / "models" / "best_checkpoint.pth",
    PROJECT_ROOT / "experiments" / "full90_v2" / "best_checkpoint.pth",
    PROJECT_ROOT / "experiments" / "run1" / "best_checkpoint.pth",
    PROJECT_ROOT / "experiments" / "run_ft" / "best_checkpoint.pth",
]

# Where to look for manifest(s) if val_preds.json not found
MANIFEST_CANDIDATES = [
    PROJECT_ROOT / "data1" / "manifest.csv",
    PROJECT_ROOT / "data" / "manifest.csv",
    PROJECT_ROOT / "manifest.csv",
]

# Where to save/expect val_preds.json
VAL_PREDS_OUT = PROJECT_ROOT / "experiments" / "run_full_ft" / "eval" / "val_preds.json"

# device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# batch size for validation prediction generation
VAL_BATCH_SIZE = 32

# max dimension for uploaded image (to avoid huge memory)
IMAGE_MAX_SIDE = 1400

# default model name fallback
MODEL_NAME_FALLBACK = "vit_base_patch16_224"

# ---------------------------------------

app = Flask(__name__, static_folder=str(WEB_DIR))

# ---------- helpers ----------
def find_existing(paths):
    for p in paths:
        if p.exists():
            return p
    return None

def find_most_recent(paths):
    existing = [p for p in paths if p.exists()]
    if not existing:
        return None
    existing.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return existing[0]

def safe_torch_load(path):
    return torch.load(str(path), map_location=DEVICE)

# ---------- model load ----------
@lru_cache(maxsize=1)
def load_checkpoint_and_model():
    ckpt_path = find_most_recent(CANDIDATE_CKPTS)
    if ckpt_path is None:
        app.logger.warning("No checkpoint found in candidate locations.")
        return None, {}, None

    app.logger.info(f"Loading checkpoint from: {ckpt_path}")
    ckpt = safe_torch_load(ckpt_path)

    # read args if present
    ckpt_args = {}
    if isinstance(ckpt, dict) and "args" in ckpt:
        ckpt_args = ckpt.get("args", {}) or {}

    model_name = ckpt_args.get("model_name", ckpt_args.get("model-name", MODEL_NAME_FALLBACK))
    drop_rate = float(ckpt_args.get("drop_rate", ckpt_args.get("drop-rate", 0.3)))
    num_classes = int(ckpt_args.get("num_classes", 2)) if "num_classes" in ckpt_args else 2

    model = timm.create_model(model_name, pretrained=False, num_classes=num_classes, drop_rate=drop_rate)

    # Try to find the state dict inside ckpt
    state = None
    if isinstance(ckpt, dict):
        if "model_state" in ckpt:
            state = ckpt["model_state"]
        elif "state_dict" in ckpt:
            state = ckpt["state_dict"]
        else:
            # if values are tensors, assume ckpt itself is state_dict
            if all(hasattr(v, "dtype") for v in ckpt.values()):
                state = ckpt
            else:
                # search nested dicts
                for k, v in ckpt.items():
                    if isinstance(v, dict) and any(hasattr(x, "dtype") for x in v.values()):
                        state = v
                        break
    else:
        state = ckpt

    if state is None:
        app.logger.warning("Could not find state dict in checkpoint; trying to use checkpoint as state.")
        state = ckpt

    # robust load (strip 'module.' if required)
    try:
        model.load_state_dict(state)
    except RuntimeError:
        # try stripping module. prefixes
        new_state = {}
        for k, v in state.items():
            new_k = k.replace("module.", "") if isinstance(k, str) else k
            new_state[new_k] = v
        model.load_state_dict(new_state)

    model.to(DEVICE)
    model.eval()
    return model, ckpt_args, ckpt_path

MODEL, CKPT_ARGS, CKPT_PATH = None, {}, None
try:
    MODEL, CKPT_ARGS, CKPT_PATH = load_checkpoint_and_model()
except Exception as e:
    app.logger.exception("Failed to load model at startup: %s", e)
    MODEL, CKPT_ARGS, CKPT_PATH = None, {}, None

# ---------- transforms ----------
def get_transform(size=224):
    return transforms.Compose([
        transforms.Resize(size),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ])

# ---------- manifest loader (simple) ----------
def load_manifest(manifest_path):
    """
    Expect CSV with columns: image_path,label  (no header or header allowed)
    label: either 0/1 or 'real'/'fake' etc. We'll coerce to 0/1.
    """
    import csv
    data = []
    p = Path(manifest_path)
    if not p.exists():
        return data
    with p.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        rows = list(reader)
        # try detect header by checking non-numeric first entry
        if len(rows) > 0 and any(s.isalpha() for s in rows[0]):
            # assume header; skip if it contains 'image' or 'label'
            header = [c.lower() for c in rows[0]]
            if ("image" in header or "path" in header) and ("label" in header):
                rows = rows[1:]
        for r in rows:
            if len(r) < 2:
                continue
            img_p = r[0].strip()
            lbl = r[1].strip()
            # coerce label
            if lbl.lower() in ("real","0","neg","negative","non-ai"):
                lab = 0
            elif lbl.lower() in ("fake","ai","1","pos","positive"):
                lab = 1
            else:
                # try int
                try:
                    lab = int(float(lbl))
                    lab = 1 if lab != 0 else 0
                except Exception:
                    # default 0
                    lab = 0
            data.append((img_p, lab))
    return data

# ---------- generate validation predictions if needed ----------
def generate_val_preds_if_missing():
    # If val_preds exists, load and return
    if VAL_PREDS_OUT.exists():
        try:
            with VAL_PREDS_OUT.open("r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass

    # Find manifest
    manifest_path = find_existing(MANIFEST_CANDIDATES)
    if manifest_path is None:
        app.logger.warning("No val_preds.json found and no manifest in candidates %s", MANIFEST_CANDIDATES)
        # fallback: return None (placeholders will be generated)
        return None

    app.logger.info(f"Found manifest at {manifest_path}. Running model on manifest to create val_preds.json (this may take a while).")
    data = load_manifest(manifest_path)
    if not data:
        app.logger.warning("Manifest was empty or could not be parsed.")
        return None

    # build transform size from ckpt args if present
    size = int(CKPT_ARGS.get("input_size", 224)) if CKPT_ARGS else 224
    tf = get_transform(size)

    imgs = []
    labels = []
    # build absolute image paths relative to project root if necessary
    for img_path, lab in data:
        p = Path(img_path)
        if not p.exists():
            # try relative to manifest parent or project root
            p_candidate = (manifest_path.parent / img_path)
            if p_candidate.exists():
                p = p_candidate
            else:
                p_candidate2 = PROJECT_ROOT / img_path
                if p_candidate2.exists():
                    p = p_candidate2
        imgs.append(str(p))
        labels.append(int(lab))

    # batch inference
    y_true = []
    y_pred = []
    y_prob = []

    # DataLoader-like batching without torch dataset dependency
    with torch.no_grad():
        for i in range(0, len(imgs), VAL_BATCH_SIZE):
            batch_paths = imgs[i:i+VAL_BATCH_SIZE]
            batch_labels = labels[i:i+VAL_BATCH_SIZE]
            tensors = []
            for pth in batch_paths:
                try:
                    im = Image.open(pth).convert("RGB")
                except Exception:
                    # if file missing, skip with zeros
                    im = Image.new("RGB", (size, size), (128,128,128))
                t = tf(im)
                tensors.append(t)
            if len(tensors) == 0:
                continue
            xb = torch.stack(tensors, dim=0).to(DEVICE)
            logits = MODEL(xb)
            if logits.dim() == 1 or logits.shape[-1] == 1:
                probs = torch.sigmoid(logits).detach().cpu().numpy()
                preds = (probs >= 0.5).astype(int)
                # ensure shapes
                probs = probs.tolist() if hasattr(probs, "tolist") else list(probs)
                preds = preds.tolist() if hasattr(preds, "tolist") else list(preds)
            else:
                probs_all = F.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
                preds = (probs_all >= 0.5).astype(int)
                probs = probs_all.tolist()
                preds = preds.tolist()
            y_true.extend(batch_labels)
            y_pred.extend([int(x) for x in preds])
            y_prob.extend([float(x) for x in probs])

    out = {"y_true": y_true, "y_pred": y_pred, "y_prob": y_prob}
    # ensure output directory
    VAL_PREDS_OUT.parent.mkdir(parents=True, exist_ok=True)
    with VAL_PREDS_OUT.open("w", encoding="utf-8") as f:
        json.dump(out, f)
    app.logger.info("Saved val_preds.json to %s", VAL_PREDS_OUT)
    return out

# ---------- plotting ----------
def create_base_plots(val_preds):
    """
    val_preds: dict with y_true, y_pred, y_prob
    writes confusion.png and roc.png into STATIC_PLOT_DIR
    """
    # placeholders to avoid race conditions
    conf_path = STATIC_PLOT_DIR / "confusion.png"
    roc_path = STATIC_PLOT_DIR / "roc.png"

    if not val_preds:
        # make simple placeholders
        if not conf_path.exists():
            Image.new("RGB", (640,480), (28,36,48)).save(conf_path)
        if not roc_path.exists():
            Image.new("RGB", (640,480), (48,28,36)).save(roc_path)
        return {"confusion": str(conf_path), "roc": str(roc_path)}

    y_true = val_preds.get("y_true", [])
    y_pred = val_preds.get("y_pred", [])
    y_prob = val_preds.get("y_prob", [])

    # ROC
    try:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)
        fig, ax = plt.subplots(figsize=(4.5,4.5))
        ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
        ax.plot([0,1],[0,1],'--', alpha=0.6)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curve")
        ax.legend(loc='lower right')
        fig.tight_layout()
        fig.savefig(roc_path)
        plt.close(fig)
    except Exception as e:
        app.logger.exception("Failed to create ROC plot: %s", e)
        if not roc_path.exists():
            Image.new("RGB", (640,480), (48,28,36)).save(roc_path)

    # Confusion
    try:
        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(4.5,3.6))
        im = ax.imshow(cm, interpolation='nearest')
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_xticks([0,1]); ax.set_yticks([0,1])
        ax.set_title("Confusion Matrix")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i,j]), ha="center", va="center",
                        color="white" if cm[i,j] > cm.max()/2 else "black")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(conf_path)
        plt.close(fig)
    except Exception as e:
        app.logger.exception("Failed to create confusion plot: %s", e)
        if not conf_path.exists():
            Image.new("RGB", (640,480), (28,36,48)).save(conf_path)

    return {"confusion": str(conf_path), "roc": str(roc_path)}

# ---------- startup: ensure val_preds & base plots exist ----------
VAL_PREDS = None
try:
    VAL_PREDS = None
    # if val_preds exist at default path, load; otherwise attempt to generate from manifest
    if VAL_PREDS_OUT.exists():
        with VAL_PREDS_OUT.open("r", encoding="utf-8") as f:
            VAL_PREDS = json.load(f)
    else:
        # generate only if model present
        if MODEL is not None:
            VAL_PREDS = generate_val_preds_if_missing()
except Exception:
    app.logger.exception("Error preparing val preds")

# create base plots (placeholder or real)
BASE_PLOTS = create_base_plots(VAL_PREDS)

# ---------- per-sample plotting ----------
def save_probability_bar(prob, out_path):
    fig, ax = plt.subplots(figsize=(6,1.2))
    ax.barh([0], [prob], color="#00bcd4")
    ax.barh([0], [1-prob], left=[prob], color="#2b3036")
    ax.set_xlim(0,1)
    ax.set_yticks([])
    ax.set_xlabel("Predicted probability for class 'AI'")
    ax.set_title(f"AI probability: {prob*100:.2f}%")
    ax.text(max(0.01, prob/2), 0, f"{prob*100:.1f}%", va="center", ha="center", color="black", fontsize=9, weight="bold")
    ax.text(min(0.99, prob + (1-prob)/2), 0, f"{(1-prob)*100:.1f}%", va="center", ha="center", color="white", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

def save_roc_with_point(prob, out_path):
    data = VAL_PREDS if VAL_PREDS else None
    if data and data.get("y_prob"):
        try:
            y_true = data['y_true']; y_prob = data['y_prob']
            fpr, tpr, th = roc_curve(y_true, y_prob)
            roc_auc = auc(fpr, tpr)
            if len(th) > 0:
                idx = min(range(len(th)), key=lambda i: abs(th[i] - prob))
                px, py = fpr[idx], tpr[idx]
            else:
                px, py = 0.0, 0.0
        except Exception:
            px, py = 0.0, 0.0
            roc_auc = None
        fig, ax = plt.subplots(figsize=(4.5,4.5))
        ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}" if roc_auc is not None else "ROC")
        ax.plot([0,1],[0,1],'--', alpha=0.6)
        ax.scatter([px], [py], c='red', s=60, zorder=10)
        ax.annotate(f"({px:.2f},{py:.2f})", (px,py), xytext=(5,-10), textcoords='offset points', color='red')
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC (with this sample)")
        ax.legend(loc='lower right')
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return
    # fallback
    fig, ax = plt.subplots(figsize=(4.5,4.5))
    ax.plot([0,1],[0,1],'--', alpha=0.6)
    ax.scatter([prob],[prob], color='red', s=60)
    ax.set_xlim(0,1); ax.set_ylim(0,1)
    ax.set_title("ROC placeholder (no val preds)")
    ax.set_xlabel("FPR (approx)")
    ax.set_ylabel("TPR (approx)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

def save_single_confusion_cell(prob, out_path):
    pred = 1 if prob >= 0.5 else 0
    fig, ax = plt.subplots(figsize=(4,3.2))
    ax.imshow([[0.6,0.4],[0.4,0.6]], cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks([0,1]); ax.set_yticks([0,1])
    ax.set_xticklabels(["Real","AI"]); ax.set_yticklabels(["Real","AI"])
    for i in range(2):
        for j in range(2):
            text = "Pred" if (j == pred) else ""
            ax.text(j, i, text, ha="center", va="center", color="white" if (i+j)%2==0 else "black")
    ax.set_title("Predicted cell (true label unknown)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

# ---------- endpoints ----------
@app.route("/predict", methods=["POST"])
def predict_endpoint():
    if 'image' not in request.files:
        return jsonify({"error":"No file part 'image' in request"}), 400
    f = request.files['image']
    if not f or f.filename == "":
        return jsonify({"error":"Empty filename"}), 400
    try:
        img = Image.open(f.stream).convert("RGB")
    except Exception as e:
        return jsonify({"error":f"Cannot read image: {e}"}), 400

    if max(img.size) > IMAGE_MAX_SIDE:
        scale = IMAGE_MAX_SIDE / max(img.size)
        img = img.resize((int(img.size[0]*scale), int(img.size[1]*scale)), Image.LANCZOS)

    if MODEL is None:
        return jsonify({"error":"Model not loaded on server. Check logs and candidate checkpoint paths."}), 503

    try:
        # infer prob
        size = int(CKPT_ARGS.get("input_size", 224)) if CKPT_ARGS else 224
        tf = get_transform(size)
        xb = tf(img).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            logits = MODEL(xb)
            if logits.dim() == 1 or logits.shape[-1] == 1:
                logits = logits.view(-1)
                prob = float(torch.sigmoid(logits).item())
            else:
                probs = F.softmax(logits, dim=1)
                prob = float(probs[0,1].cpu().numpy())
            label = "ai" if prob >= 0.5 else "real"
    except Exception as e:
        app.logger.exception("Prediction failed")
        return jsonify({"error":f"Prediction failed: {e}"}), 500

    fid = f"{int(time.time())}_{uuid.uuid4().hex[:8]}"
    sample_dir = STATIC_PLOT_DIR / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    sample_img_path = sample_dir / f"{fid}.jpg"
    img.save(sample_img_path, quality=85)

    pb = STATIC_PLOT_DIR / f"prob_bar_{fid}.png"
    rp = STATIC_PLOT_DIR / f"roc_point_{fid}.png"
    cp = STATIC_PLOT_DIR / f"cm_single_{fid}.png"
    try:
        save_probability_bar(prob, pb)
        save_roc_with_point(prob, rp)
        save_single_confusion_cell(prob, cp)
    except Exception:
        app.logger.exception("Per-sample plotting failed")

    resp = {
        "probability": prob,
        "label": label,
        "plots": {
            "prob_bar": f"/plot/{pb.name}",
            "roc_point": f"/plot/{rp.name}",
            "pred_cell": f"/plot/{cp.name}",
            "full_confusion": "/plot/confusion.png" if (STATIC_PLOT_DIR / "confusion.png").exists() else None,
            "base_roc": "/plot/roc.png" if (STATIC_PLOT_DIR / "roc.png").exists() else None
        },
        "sample_image": f"/plot/samples/{sample_img_path.name}"
    }
    return jsonify(resp)

@app.route("/plot/<path:filename>")
def serve_plot(filename):
    return send_from_directory(str(STATIC_PLOT_DIR.resolve()), filename)

@app.route("/metrics")
def metrics():
    # returns confusion matrix and roc_auc if available
    val = None
    if VAL_PREDS_OUT.exists():
        try:
            with VAL_PREDS_OUT.open("r", encoding="utf-8") as f:
                val = json.load(f)
        except Exception:
            val = None
    if val:
        try:
            y_true = val["y_true"]; y_prob = val["y_prob"]; y_pred = val.get("y_pred", None)
            out = {}
            out["roc_auc"] = float(auc(*roc_curve(y_true, y_prob)[:2]))
            out["confusion_matrix"] = confusion_matrix(y_true, y_pred).tolist() if y_pred is not None else None
            return jsonify(out)
        except Exception as e:
            app.logger.exception("Failed to compute metrics")
            return jsonify({"error": str(e)}), 500
    return jsonify({"error":"val_preds.json not found"}), 404

# serve SPA files
@app.route("/", defaults={"path":""})
@app.route("/<path:path>")
def serve_app(path):
    full = WEB_DIR / path
    if path and full.exists():
        return send_from_directory(str(WEB_DIR), path)
    return send_from_directory(str(WEB_DIR), "index.html")

# ---------- run ----------
if __name__ == "__main__":
    app.logger.info("Project root: %s", PROJECT_ROOT)
    app.logger.info("Static plot dir: %s", STATIC_PLOT_DIR)
    if CKPT_PATH:
        app.logger.info("Loaded checkpoint at: %s", CKPT_PATH)
    else:
        app.logger.warning("No checkpoint loaded. /predict will 503 until a checkpoint exists in candidate paths.")
    # attempt to generate val_preds if possible
    try:
        VAL_PREDS = VAL_PREDS if (VAL_PREDS is not None) else generate_val_preds_if_missing()
        BASE_PLOTS = create_base_plots(VAL_PREDS)
    except Exception:
        app.logger.exception("Error creating base plots at startup")
    app.run(host="0.0.0.0", port=5000, debug=False)
