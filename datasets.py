# src/datasets.py
# Simple dataset utilities for Ai-vs-Real project.
# Reads a CSV manifest with columns: filepath,label,source (source optional)
# Returns torchvision tensors ready for a ViT (3x224x224)

import csv
import os
from PIL import Image, ImageFile
from typing import Optional, Tuple
import torch
from torch.utils.data import Dataset
from torchvision import transforms

# ========================================
# Allow loading truncated images
ImageFile.LOAD_TRUNCATED_IMAGES = True
# ========================================

DEFAULT_MEAN = [0.485, 0.456, 0.406]
DEFAULT_STD = [0.229, 0.224, 0.225]
MAX_SIZE = 1024  # Maximum width or height for any image
LOG_FILE = "problematic_images.log"

# Clear previous log at start
open(LOG_FILE, "w").close()

class ImageManifestDataset(Dataset):
    """
    CSV manifest format:
    filepath,label,source (header optional)
    label: integer 0 or 1
    """
    def __init__(self, manifest_path: str, transform: Optional[transforms.Compose] = None):
        if not os.path.exists(manifest_path):
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")
        self.items = []
        with open(manifest_path, newline='') as f:
            reader = csv.reader(f)
            rows = list(reader)
            # support header
            if len(rows) > 0 and rows[0][0].lower() == "filepath":
                rows = rows[1:]
            for r in rows:
                if len(r) < 2:
                    continue
                path, label = r[0].strip(), r[1].strip()
                if not os.path.isabs(path):
                    path = os.path.join(os.getcwd(), path)
                try:
                    lab = int(label)
                except:
                    continue
                self.items.append((path, lab))
        if len(self.items) == 0:
            raise ValueError(f"No valid items found in manifest: {manifest_path}")
        self.transform = transform or self.default_transform()

    def default_transform(self):
        return transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(DEFAULT_MEAN, DEFAULT_STD),
        ])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.items[idx]
        try:
            with Image.open(path) as img:
                img = img.convert("RGB")

                # Resize very large images
                if max(img.size) > MAX_SIZE:
                    img.thumbnail((MAX_SIZE, MAX_SIZE))

                if self.transform:
                    img = self.transform(img)

            return img, int(label)

        except Exception as e:
            # Log problematic images to a file instead of flooding console
            with open(LOG_FILE, "a") as f:
                f.write(f"{path} -> {e}\n")

            # Return dummy image to keep training safe
            dummy = torch.zeros(3, 224, 224)
            return dummy, int(label)


def build_transforms(train: bool = True):
    """
    Return torchvision transforms for training or validation.
    Training transforms are modest to keep things stable for beginners.
    """
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.1, 0.1, 0.1, 0.02),
            transforms.ToTensor(),
            transforms.Normalize(DEFAULT_MEAN, DEFAULT_STD),
        ])
    else:
        return transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(DEFAULT_MEAN, DEFAULT_STD),
        ])
