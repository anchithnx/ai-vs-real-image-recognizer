# backend/app.py
import os
from io import BytesIO
from pathlib import Path
import time

from flask import Flask, request, jsonify, send_from_directory, send_file, abort
from flask_cors import CORS

import torch
import timm
from PIL import Image
import torchvision.transforms as T
import numpy as np
import json

# for plotting & metrics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve, auc, roc_auc_score

# -------- CONFIG ----------
MODEL_NAME = os.environ.get("MODEL_NAME", "vit_base_patch16_224")
CHECKPOINT_PATH = os.environ.get("CHECKPOINT_PATH", "models/best_checkpoint.pth")
INPUT_SIZE = int(os.environ.get("INPUT_SIZE", 224))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASS_NAMES = ["Real", "AI"]
# optional: path to validation manifest CSV (image_path,label)
# If set, server will compute metrics on demand using this manifest.
MANIFEST_PATH = os.environ.get("MANIFEST_PATH", "")
# optional directory where precomputed metrics files may live (val_report.json, confusion_matrix.json)
METRICS_DIR = os.environ.get("METRICS_DIR", "models")
# --------------------------

app = Flask(__name__, static_folder="../web", static_url_path="/")
CORS(app)

# ---------- model load ----------
def load_model(model_name: str, checkpoint_path: str):
    print(f"[backend] Loading model {model_name} -> {checkpoint_path} on {DEVICE}")
    model = timm.create_model(model_name, pretrained=False, num_classes=2)
    model.to(DEVICE)

    if not Path(checkpoint_path).exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=DEVICE)
    if isinstance(ckpt, dict) and "model_state" in ckpt:
        state = ckpt["model_state"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    else:
        state = ckpt

    try:
        model.load_state_dict(state)
    except RuntimeError:
        new_state = {}
        for k, v in state.items():
            new_k = k.replace("module.", "") if k.startswith("module.") else k
            new_state[new_k] = v
        model.load_state_dict(new_state)

    model.eval()
    print("[backend] Model loaded.")
    return model

MODEL = load_model(MODEL_NAME, CHECKPOINT_PATH)

# ---------- preprocessing (must match training) ----------
normalize = T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])
preprocess = T.Compose([
    T.Resize(int(INPUT_SIZE * 1.14)),
    T.CenterCrop(INPUT_SIZE),
    T.ToTensor(),
    normalize,
])

# ---------- small image heuristics ----------
def simple_analysis(pil_img: Image.Image):
    arr = np.array(pil_img.convert("L")).astype(np.float32) / 255.0
    brightness = float(arr.mean())
    variance = float(arr.var())
    heur = []
    if variance < 0.002:
        heur.append("very smooth textures")
    elif variance < 0.008:
        heur.append("smooth regions/low texture")
    else:
        heur.append("good texture/edge detail")
    if brightness > 0.8:
        heur.append("bright image")
    elif brightness < 0.15:
        heur.append("dark image")
    return {"brightness": round(brightness, 4), "intensity_variance": round(variance, 6), "heuristic": ", ".join(heur)}

# ---------- inference endpoint ----------
@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "no image provided"}), 400
    f = request.files["image"]
    option = request.form.get("option", "basic")
    try:
        pil_img = Image.open(BytesIO(f.read())).convert("RGB")
    except Exception as e:
        return jsonify({"error": f"invalid image - {e}"}), 400

    analysis = simple_analysis(pil_img)
    input_tensor = preprocess(pil_img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = MODEL(input_tensor)
        if logits.ndim == 1 or logits.shape[-1] == 1:
            logit = logits.view(-1)
            prob = float(torch.sigmoid(logit).cpu().numpy()[0])
        else:
            probs = torch.softmax(logits, dim=1)
            prob = float(probs[:, 1].cpu().numpy()[0])
    label = CLASS_NAMES[1] if prob >= 0.5 else CLASS_NAMES[0]
    return jsonify({"label": label, "probability": round(prob, 4), "option": option, "analysis": analysis})

# ---------- metrics utilities ----------
def try_load_precomputed():
    """Try to load precomputed metrics files from METRICS_DIR."""
    md = Path(METRICS_DIR)
    report = None
    cm = None
    auc_val = None
    # val_report.json (classification report) suggestion
    report_path = md / "val_report.json"
    cm_path = md / "confusion_matrix.json"
    auc_path = md / "roc_auc.json"
    if report_path.exists():
        try:
            with open(report_path, "r") as fh:
                report = json.load(fh)
        except Exception:
            report = None
    if cm_path.exists():
        try:
            with open(cm_path, "r") as fh:
                cm = json.load(fh)  # expecting nested lists
        except Exception:
            cm = None
    if auc_path.exists():
        try:
            with open(auc_path, "r") as fh:
                auc_val = json.load(fh).get("roc_auc", None)
        except Exception:
            auc_val = None
    return report, cm, auc_val

def compute_metrics_from_manifest(manifest_path, batch_size=16, max_samples=None):
    """
    Expects manifest CSV with two columns: image_path,label (0 or 1)
    Returns dict: {y_true, y_prob, confusion_matrix, roc_auc}
    """
    import csv
    rows = []
    with open(manifest_path, newline="") as csvfile:
        reader = csv.reader(csvfile)
        for r in reader:
            if len(r) < 2:
                continue
            path, label = r[0].strip(), r[1].strip()
            try:
                lab = int(label)
            except:
                lab = 1 if label.lower().startswith("a") or label.lower().startswith("ai") else 0
            rows.append((path, lab))
            if max_samples and len(rows) >= max_samples:
                break
    if len(rows) == 0:
        raise ValueError("manifest empty or wrong format")

    y_true = []
    y_prob = []
    MODEL.eval()
    device = DEVICE
    # batch processing
    for i in range(0, len(rows), batch_size):
        batch = rows[i:i+batch_size]
        imgs = []
        for p, _ in batch:
            try:
                img = Image.open(p).convert("RGB")
            except Exception:
                # try relative to project
                img = Image.open(Path(p)).convert("RGB")
            imgs.append(preprocess(img))
        x = torch.stack(imgs).to(device)
        with torch.no_grad():
            logits = MODEL(x)
            if logits.ndim == 1 or logits.shape[-1] == 1:
                probs = torch.sigmoid(logits.view(-1)).cpu().numpy().tolist()
            else:
                probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy().tolist()
        for (_, lab), prob in zip(batch, probs):
            y_true.append(int(lab))
            y_prob.append(float(prob))

    import numpy as _np
    y_true = _np.array(y_true)
    y_prob = _np.array(y_prob)
    y_pred = (y_prob >= 0.5).astype(int)
    cm = confusion_matrix(y_true, y_pred).tolist()
    try:
        roc_auc = float(roc_auc_score(y_true, y_prob))
    except Exception:
        roc_auc = None
    return {"y_true": y_true.tolist(), "y_prob": y_prob.tolist(), "confusion_matrix": cm, "roc_auc": roc_auc}

# cache last computed results (in-memory)
_METRICS_CACHE = {"ts": None, "data": None}

def get_or_compute_metrics():
    """Return metrics dict; prefer precomputed files, else compute from manifest if available."""
    # prefer cached within last 5 minutes
    now = time.time()
    if _METRICS_CACHE["ts"] and now - _METRICS_CACHE["ts"] < 300 and _METRICS_CACHE["data"] is not None:
        return _METRICS_CACHE["data"]

    report, cm_pre, auc_pre = try_load_precomputed()
    if cm_pre is not None or report is not None:
        # construct a minimal metrics dict
        metrics = {"report": report, "confusion_matrix": cm_pre, "roc_auc": auc_pre}
        _METRICS_CACHE.update({"ts": now, "data": metrics})
        return metrics

    if MANIFEST_PATH:
        metrics = compute_metrics_from_manifest(MANIFEST_PATH)
        # keep only necessary parts to return
        minimal = {"confusion_matrix": metrics["confusion_matrix"], "roc_auc": metrics["roc_auc"]}
        _METRICS_CACHE.update({"ts": now, "data": minimal})
        return minimal

    # nothing available
    raise FileNotFoundError("No precomputed metrics found and MANIFEST_PATH not set. Set MANIFEST_PATH env var or add val_report.json / confusion_matrix.json in METRICS_DIR.")

# ---------- endpoints for metrics & plots ----------
@app.route("/metrics", methods=["GET"])
def metrics():
    try:
        m = get_or_compute_metrics()
        return jsonify(m)
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 404
    except Exception as e:
        return jsonify({"error": f"failed to compute metrics: {e}"}), 500

def plot_confusion_matrix_png(cm, class_names=CLASS_NAMES):
    fig, ax = plt.subplots(figsize=(5,4))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=range(len(class_names)), yticks=range(len(class_names)),
           xticklabels=class_names, yticklabels=class_names,
           ylabel="True label", xlabel="Predicted label", title="Confusion Matrix")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    thresh = (max(max(row) for row in cm) if cm else 0) / 2.0
    for i in range(len(cm)):
        for j in range(len(cm[0])):
            ax.text(j, i, str(cm[i][j]), ha="center", va="center",
                    color="white" if cm[i][j] > thresh else "black")
    fig.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    buf.seek(0)
    return buf

def plot_roc_png(y_true, y_prob):
    if len(set(y_true)) < 2:
        # cannot compute ROC if only one class present
        fig, ax = plt.subplots(figsize=(5,4))
        ax.text(0.5, 0.5, "ROC not available (single class present)", ha="center", va="center")
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=150)
        plt.close(fig)
        buf.seek(0)
        return buf

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc_val = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(5,4))
    ax.plot(fpr, tpr, lw=2, label=f'ROC curve (area = {roc_auc_val:.3f})')
    ax.plot([0,1], [0,1], linestyle='--', lw=1, color='gray')
    ax.set_xlim([-0.01,1.01]); ax.set_ylim([-0.01,1.01])
    ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate'); ax.set_title('Receiver Operating Characteristic')
    ax.legend(loc="lower right")
    fig.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    buf.seek(0)
    return buf

@app.route("/plot/confusion.png", methods=["GET"])
def plot_confusion():
    try:
        m = get_or_compute_metrics()
        cm = m.get("confusion_matrix")
        if cm is None:
            return jsonify({"error": "confusion matrix not available"}), 404
        buf = plot_confusion_matrix_png(cm)
        return send_file(buf, mimetype="image/png")
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 404
    except Exception as e:
        return jsonify({"error": f"error plotting confusion matrix: {e}"}), 500

@app.route("/plot/roc.png", methods=["GET"])
def plot_roc():
    try:
        # prefer precomputed arrays if available (val_report won't have raw preds)
        # if manifest available, compute full y_true,y_prob
        if MANIFEST_PATH:
            computed = compute_metrics_from_manifest(MANIFEST_PATH)
            y_true = computed["y_true"]
            y_prob = computed["y_prob"]
        else:
            # try to load from METRICS_DIR a file containing y_true/y_prob (e.g., predictions.npz)
            preds_path = Path(METRICS_DIR) / "predictions.npz"
            if preds_path.exists():
                import numpy as _np
                data = _np.load(str(preds_path))
                y_true = data["y_true"].tolist()
                y_prob = data["y_prob"].tolist()
            else:
                # fallback to precomputed summary with roc_auc only (can't make curve)
                m = get_or_compute_metrics()
                if m.get("roc_auc") is None:
                    return jsonify({"error": "no raw predictions available to draw ROC. Set MANIFEST_PATH or provide predictions.npz with y_true/y_prob."}), 404
                # produce a small image with ROC AUC only
                fig, ax = plt.subplots(figsize=(5,4))
                ax.text(0.5, 0.5, f"ROC AUC = {m.get('roc_auc'):.3f}", ha="center", va="center", fontsize=14)
                buf = BytesIO()
                fig.savefig(buf, format="png", dpi=150)
                plt.close(fig)
                buf.seek(0)
                return send_file(buf, mimetype="image/png")

        buf = plot_roc_png(y_true, y_prob)
        return send_file(buf, mimetype="image/png")
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 404
    except Exception as e:
        return jsonify({"error": f"error plotting ROC: {e}"}), 500

# serve index.html
@app.route("/", methods=["GET"])
def index():
    return send_from_directory(app.static_folder, "index.html")

if __name__ == "__main__":
    print(f"Starting server device={DEVICE}, MANIFEST_PATH={MANIFEST_PATH}, METRICS_DIR={METRICS_DIR}")
    app.run(host="0.0.0.0", port=5000, debug=False)
