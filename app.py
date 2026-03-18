# backend/app.py
import os
from io import BytesIO
from pathlib import Path

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

import torch
import timm
from PIL import Image
import torchvision.transforms as T
import numpy as np

# -------- CONFIG ----------
MODEL_NAME = os.environ.get("MODEL_NAME", "vit_base_patch16_224")
CHECKPOINT_PATH = os.environ.get("CHECKPOINT_PATH", "models/best_checkpoint.pth")
INPUT_SIZE = int(os.environ.get("INPUT_SIZE", 224))  # vit usually 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASS_NAMES = ["Real", "AI"]  # 0 -> Real, 1 -> AI
# --------------------------

app = Flask(__name__, static_folder="../web", static_url_path="/")
CORS(app)  # enable for local dev (same-origin if served from Flask)

def load_model(model_name: str, checkpoint_path: str):
    print(f"Loading model {model_name} on {DEVICE} ...")
    # Create model (num_classes=2)
    model = timm.create_model(model_name, pretrained=False, num_classes=2)
    model.to(DEVICE)

    if not Path(checkpoint_path).exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=DEVICE)
    # support two styles: whole state_dict or dict with 'model_state'
    if isinstance(ckpt, dict) and "model_state" in ckpt:
        state = ckpt["model_state"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    else:
        # assume ckpt is the state_dict itself
        state = ckpt

    # Try loading (allow missing keys if needed)
    try:
        model.load_state_dict(state)
    except RuntimeError:
        # try stripping "module." prefix from keys (if saved from DataParallel)
        new_state = {}
        for k, v in state.items():
            new_k = k.replace("module.", "") if k.startswith("module.") else k
            new_state[new_k] = v
        model.load_state_dict(new_state)

    model.eval()
    print("Model loaded.")
    return model

# load model at startup
MODEL = load_model(MODEL_NAME, CHECKPOINT_PATH)

# Preprocessing pipeline (ImageNet normalization; adapt if you used custom)
normalize = T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])
preprocess = T.Compose([
    T.Resize(int(INPUT_SIZE * 1.14)),
    T.CenterCrop(INPUT_SIZE),
    T.ToTensor(),
    normalize,
])

def simple_analysis(pil_img: Image.Image):
    """
    Small heuristic analysis returned to the UI:
    - brightness mean
    - intensity variance (proxy for texture)
    - a short heuristic string
    """
    arr = np.array(pil_img.convert("L")).astype(np.float32) / 255.0
    brightness = float(arr.mean())
    variance = float(arr.var())
    heur = []
    if variance < 0.002:  # very low variance -> very smooth
        heur.append("very smooth textures")
    elif variance < 0.008:
        heur.append("smooth regions, low texture")
    else:
        heur.append("good texture/edge detail")

    if brightness > 0.8:
        heur.append("bright image")
    elif brightness < 0.15:
        heur.append("dark image")

    return {
        "brightness": round(brightness, 4),
        "intensity_variance": round(variance, 6),
        "heuristic": ", ".join(heur)
    }

@app.route("/predict", methods=["POST"])
def predict():
    """
    Expect form-data:
      - image: file
      - option: "basic" | "percentage" | "analysis" (optional)
    Returns JSON: { label, probability, analysis }
    """
    if "image" not in request.files:
        return jsonify({"error": "no image provided"}), 400

    f = request.files["image"]
    option = request.form.get("option", "basic")

    try:
        pil_img = Image.open(BytesIO(f.read())).convert("RGB")
    except Exception as e:
        return jsonify({"error": f"invalid image - {e}"}), 400

    # analysis heuristics for UI if requested
    analysis = simple_analysis(pil_img)

    # preprocess
    input_tensor = preprocess(pil_img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = MODEL(input_tensor)
        # handle single-logit or two-class
        if logits.ndim == 1 or logits.shape[-1] == 1:
            # single-logit head -> sigmoid
            logit = logits.view(-1)
            prob = float(torch.sigmoid(logit).cpu().numpy()[0])
        else:
            probs = torch.softmax(logits, dim=1)
            prob = float(probs[:, 1].cpu().numpy()[0])  # class 1 = AI

    label = CLASS_NAMES[1] if prob >= 0.5 else CLASS_NAMES[0]
    result = {
        "label": label,
        "probability": round(prob, 4),
        "option": option,
        "analysis": analysis
    }
    return jsonify(result)

# serve static index.html (from ../web/index.html)
@app.route("/", methods=["GET"])
def index():
    return send_from_directory(app.static_folder, "index.html")

if __name__ == "__main__":
    # Useful to control via env vars:
    # MODEL_NAME, CHECKPOINT_PATH, INPUT_SIZE
    print(f"Starting server on device={DEVICE}")
    app.run(host="0.0.0.0", port=5000, debug=False)
