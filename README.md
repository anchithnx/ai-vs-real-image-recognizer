# AI vs Real Image Recognizer

An intelligent binary image classification system built to distinguish **AI-generated images** (from models like DALL·E, Midjourney, and Stable Diffusion) from **real-world photographs**. Powered by a fine-tuned **Vision Transformer (ViT)** model and deployed with a Flask web application, this system achieves **88.2% accuracy** and provides visual prediction metrics in real time.

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Model Architecture](#model-architecture)
- [Dataset & Preprocessing](#dataset--preprocessing)
- [Performance Metrics](#performance-metrics)
- [System Requirements](#system-requirements)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Installation & Setup](#installation--setup)
- [Usage](#usage)
- [Limitations](#limitations)
- [Future Enhancements](#future-enhancements)
- [Team & Acknowledgements](#team--acknowledgements)
- [References](#references)

---

## Overview

The rapid rise of generative AI models has made synthetic imagery nearly indistinguishable from authentic photography, creating challenges in digital integrity, media verification, and misinformation prevention. The **AI vs Real Image Recognizer** addresses this by analyzing global image patterns, structural inconsistencies, and long-range contextual cues using a transformer-based architecture rather than traditional convolutional neural networks (CNNs).

This project was developed as a Mini Project (`BCS586`) for the Bachelor of Engineering in Computer Science & Engineering at **Vivekananda College of Engineering & Technology (VCET), Puttur**, affiliated with **Visvesvaraya Technological University (VTU), Belagavi**.

---

## Key Features

- **Vision Transformer Classification:** Fine-tuned `vit_base_patch16_224` model capable of capturing subtle global inconsistencies in synthetic images.
- **Interactive Web Interface:** Clean, responsive Flask-powered web app running locally (`localhost:5000`) supporting `JPG`, `PNG`, and `WEBP` uploads (≤ 8 MB).
- **Confidence & Visual Metrics:** Displays:
  - AI confidence percentage and final label (`Real (Authentic)` or `Fake (AI)`).
  - Predicted probability bar chart.
  - Sample location on the validation **ROC curve**.
  - Predicted quadrant on the **Confusion Matrix**.
- **Efficient Weight Caching:** Leverages `timm` and `TensorFlowCache` for streamlined model loading and reproducibility.

---

## Model Architecture

The system uses a pretrained **Vision Transformer (`vit_base_patch16_224`)** loaded via the `timm` library and fine-tuned in PyTorch:

1. **Input Layer:** Accepts static images uploaded by the user or from the dataset.
2. **Preprocessing Layer:** Resizes images to $224 \times 224$ pixels, normalizes them with ImageNet statistics, and converts them to PyTorch tensors.
3. **Feature Extraction Layer (ViT):**
   - **Patch Embedding:** Splits each $224 \times 224$ image into non-overlapping $16 \times 16$ patches and projects them into embedding vectors.
   - **Positional Encoding:** Adds spatial position information to each patch embedding.
   - **Transformer Encoder:** Uses multi-head self-attention to learn global relationships across patches.
   - **`[CLS]` Token:** Aggregates a global representation of the entire image.
4. **Classification Head:** A fully connected linear layer followed by a **Softmax** function outputs class probabilities for **AI** vs **Real**.

### Training Hyperparameters

| Parameter | Value |
| :--- | :--- |
| **Model** | `vit_base_patch16_224` |
| **Learning Rate** | $1 \times 10^{-4}$ |
| **Batch Size** | `16` |
| **Epochs** | `12` |
| **Optimizer** | `AdamW` |
| **Loss Function** | `CrossEntropyLoss` |
| **Scheduler** | `CosineAnnealingLR` |

---

## Dataset & Preprocessing

The model is trained on the **AI Generated vs Real Images Dataset** sourced from Kaggle, containing a balanced set of ~1,000 images:

| Category | Number of Images |
| :--- | :--- |
| **AI-Generated** (Midjourney, DALL·E, Stable Diffusion) | ~500 |
| **Real Photographs** | ~500 |
| **Total** | **~1,000** |

**Data Split:**
- **Training Set:** 70% (~700 images)
- **Validation Set:** 20% (~200 images)
- **Testing Set:** 10% (~100 images)

**Preprocessing & Augmentation:**
- **Resizing:** All images resized to $224 \times 224$ pixels.
- **Normalization:** Standard ImageNet statistics ($\text{Mean} = [0.485, 0.456, 0.406]$, $\text{Std} = [0.229, 0.224, 0.225]$).
- **Training Augmentations:** Random rotations, horizontal flips, random cropping, color jitter, and brightness/contrast variations.

---

## Performance Metrics

Evaluated on the unseen test set using Scikit-learn metrics:

| Metric | Value |
| :--- | :--- |
| **Accuracy** | **88.2%** |
| **Precision** | **88.4%** |
| **Recall** | **88.1%** |
| **F1 Score** | **88.2%** |

$$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN} \quad | \quad \text{Precision} = \frac{TP}{TP + FP} \quad | \quad \text{Recall} = \frac{TP}{TP + FN}$$

$$F1 = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$

---

## System Requirements

| Category | Minimum | Recommended |
| :--- | :--- | :--- |
| **OS** | Windows 10/11, Ubuntu 22.04+, macOS | Ubuntu 22.04+ / Windows 11 |
| **Python** | Python 3.10+ | Python 3.10+ |
| **Processor** | Intel Core i5 / AMD Ryzen 5 | Intel Core i7 / AMD Ryzen 7 |
| **RAM** | 8 GB | 16 GB |
| **Storage** | 10 GB SSD | 10 GB+ SSD |
| **GPU** | CPU supported (slower training) | NVIDIA RTX 3050 or higher (or Google Colab GPU) |

---

## Tech Stack

- **Language:** Python 3.10+
- **Deep Learning:** PyTorch, Torchvision, `timm` (PyTorch Image Models)
- **Model Caching:** TensorFlowCache
- **Backend & Web Framework:** Flask
- **Frontend:** HTML5, CSS3 (custom responsive UI)
- **Data & Metrics:** NumPy, Pandas, Scikit-learn, Matplotlib, Seaborn, Pillow (PIL)
- **Development Environment:** VS Code, Google Colab

---

## Project Structure

Based on the project codebase:

```text
PROJECT/
├── backend/
│   ├── models/                # Saved model checkpoints (best_checkpoint.pth)
│   ├── manifest.csv           # Dataset manifest file
│   ├── requirements.txt       # Python dependencies
│   └── server.py              # Flask backend server for inference & metrics
├── src/
│   ├── create_manifest.py     # Generates CSV manifest from dataset directories
│   ├── datasets.py            # ImageManifestDataset & data transforms
│   ├── train_full.py          # Full ViT training & validation script
│   ├── eval.py                # Evaluation metrics, ROC curve & confusion matrix
│   └── infer.py               # Standalone inference script
├── web/
│   ├── static/                # Static assets and generated plots
│   └── index.html             # Web application frontend interface
└── experiments/               # Training logs, evaluation plots & checkpoints
    └── run_full_ft/
        ├── best_checkpoint.pth
        └── eval/
            ├── calibration.png
            ├── confusion_matrix.png
            ├── roc_curve.png
            └── val_report.json
```

---

## Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd PROJECT
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # Linux/macOS
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r backend/requirements.txt
   ```
   *(Core packages include `torch`, `torchvision`, `timm`, `flask`, `pillow`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`, and `seaborn`.)*

4. **Ensure trained weights are available:**
   Place your trained model checkpoint (`best_checkpoint.pth`) in `experiments/run_full_ft/` or `backend/models/`.

---

## Usage

### 1. Training the Model
Run the training script to fine-tune the Vision Transformer on your dataset manifest:
```bash
python src/train_full.py --manifest data/manifest_clean.csv
```

### 2. Running the Web Application
Start the Flask backend server:
```bash
python backend/server.py
```
Open your browser and navigate to **`http://localhost:5000`**.

1. Click **Choose Image** to upload a `JPG`, `PNG`, or `WEBP` image (max 8 MB).
2. View the classification label (`Real (Authentic)` or `Fake (AI)`), AI confidence score, probability bar, ROC curve location, and predicted confusion matrix cell.

---

## Limitations

- **Dataset Bias:** Performance depends on the diversity of generative models represented in the training set.
- **Image Resolution Sensitivity:** Low-resolution or heavily filtered real photos can occasionally confuse the classifier.
- **Style Overlap:** Highly photorealistic outputs from newer tools like DALL·E 3 or Midjourney may occasionally be misclassified.
- **Compute Requirements:** Fine-tuning Vision Transformers benefits significantly from GPU acceleration.

---

## Future Enhancements

- **Video & Deepfake Detection:** Extend the pipeline to analyze video frames in real time.
- **Hybrid Architectures:** Combine CNNs (for local texture artifacts) with Vision Transformers (for global context).
- **Explainable AI (XAI):** Integrate attention heatmaps or saliency maps to highlight regions influencing the prediction.
- **Continual Learning:** Periodically retrain on emerging generative models to prevent accuracy drift.

---

## Team & Acknowledgements

**Project Title:** AI vs Real Image Recognizer (Mini Project – `BCS586`)  
**Institution:** Vivekananda College of Engineering & Technology, Puttur  
**University:** Visvesvaraya Technological University (VTU), Belagavi  
**Academic Year:** 2025–2026

| Name | USN |
| :--- | :--- |
| Anchith Shanthivana C | `4VP23CS008` |
| Bhavish B | `4VP23CS020` |
| Hardhik R Naik | `4VP23CS032` |
| Mannith N Gowda | `4VP23CS046` |

- **Project Guide:** Prof. Krishna Mohana A J, Assistant Professor, Dept. of CSE
- **Project Coordinator:** Prof. Radhika Shetty D S, Dept. of CSE
- **Head of Department:** Prof. Pradeep Kumar K G, Dept. of CSE

---

## References

1. Dosovitskiy A. et al., *"An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale,"* ICLR, 2021.
2. Goodfellow I. et al., *"Generative Adversarial Networks,"* NeurIPS, 2014.
3. Wightman R., *"PyTorch Image Models (timm): A Collection of Pretrained Vision Models,"* GitHub Technical Report, 2023.
4. Kaggle Contributors, *"AI Generated vs Real Images Dataset,"* Kaggle Datasets, 2023.
5. Vaswani A. et al., *"Attention Is All You Need,"* NeurIPS, 2017.