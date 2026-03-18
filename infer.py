# scripts/infer_image.py
"""
Simple single-image inference for your ViT linear-probe.

Usage:
  python scripts/infer_image.py \
      --image path/to/image.jpg \
      --checkpoint experiments/run1/best_checkpoint.pth \
      --model-name vit_base_patch16_224 \
      --device cuda

Outputs predicted label and probability.
"""

import argparse
from pathlib import Path
import torch
import torch.nn.functional as F
from PIL import Image, ImageFile
from torchvision import transforms
import timm
import json

# allow slightly truncated images if needed
ImageFile.LOAD_TRUNCATED_IMAGES = True

DEFAULT_MEAN = [0.485, 0.456, 0.406]
DEFAULT_STD  = [0.229, 0.224, 0.225]

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--image", type=str, required=True, help="Path to input image")
    p.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint (best_checkpoint.pth)")
    p.add_argument("--model-name", type=str, default="vit_base_patch16_224", help="timm model name used in training")
    p.add_argument("--device", type=str, default=None, help="cuda or cpu (default: cuda if available)")
    p.add_argument("--input-size", type=int, default=224, help="crop/resize size used during training")
    p.add_argument("--label-map", type=str, default=None, help="JSON file or inline mapping like '{\"0\":\"real\",\"1\":\"ai\"}'")
    return p.parse_args()

def build_transform(input_size: int):
    return transforms.Compose([
        transforms.Resize(int(input_size*256/224)),  # same pattern as training default
        transforms.CenterCrop(input_size),
        transforms.ToTensor(),
        transforms.Normalize(DEFAULT_MEAN, DEFAULT_STD),
    ])

def load_checkpoint(checkpoint_path: Path, model_name: str, device: torch.device):
    # create model skeleton
    model = timm.create_model(model_name, pretrained=False, num_classes=2)
    # load checkpoint
    ck = torch.load(str(checkpoint_path), map_location=device)
    if "model_state" in ck:
        state = ck["model_state"]
    else:
        state = ck
    # Some checkpoints may have a wrapper (DataParallel) keys — try to load flexibly
    try:
        model.load_state_dict(state)
    except RuntimeError:
        # attempt to strip "module." prefix
        new_state = {}
        for k,v in state.items():
            nk = k.replace("module.", "") if k.startswith("module.") else k
            new_state[nk] = v
        model.load_state_dict(new_state)
    model.to(device)
    model.eval()
    return model

def predict(model, img_tensor, device):
    img = img_tensor.unsqueeze(0).to(device)  # add batch dim
    with torch.no_grad():
        logits = model(img)
        logits = logits.detach().cpu()
        # binary head possibilities:
        #  - logits shape (1,): single logit (sigmoid)
        #  - logits shape (1,2): two-class logits (softmax)
        if logits.ndim == 1 or logits.shape[1] == 1:
            # single logit
            logit = logits.view(-1)
            prob1 = torch.sigmoid(logit).item()
            # map to two-class probability for class 1
            probs = [1.0 - prob1, prob1]
            pred = 1 if prob1 >= 0.5 else 0
        else:
            probs = F.softmax(logits, dim=1).squeeze(0).tolist()
            pred = int(torch.argmax(torch.tensor(probs)).item())
    return pred, probs

def main():
    args = parse_args()
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    # load and preprocess image
    img_path = Path(args.image)
    if not img_path.exists():
        raise FileNotFoundError(f"Image not found: {img_path}")
    img = Image.open(str(img_path)).convert("RGB")
    tr = build_transform(args.input_size)
    img_t = tr(img)

    # load model
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    model = load_checkpoint(ckpt_path, args.model_name, device)

    # predict
    pred, probs = predict(model, img_t, device)

    # label mapping
    label_map = {0: "0", 1: "1"}
    if args.label_map:
        # try to parse JSON or dict-like string, or load file
        try:
            # if it's a file path
            lm_path = Path(args.label_map)
            if lm_path.exists():
                with open(lm_path, "r", encoding="utf-8") as f:
                    lm = json.load(f)
            else:
                lm = json.loads(args.label_map)
            # ensure keys are ints
            label_map = {int(k): v for k, v in lm.items()}
        except Exception:
            print("Warning: failed to parse --label-map; using default numeric labels.")

    # print result
    print("Input:", str(img_path))
    print("Predicted class index:", pred)
    print("Probabilities:", probs)
    print("Predicted label:", label_map.get(pred, str(pred)))

if __name__ == "__main__":
    main()
