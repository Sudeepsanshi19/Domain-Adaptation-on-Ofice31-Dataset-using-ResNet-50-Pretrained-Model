# Cross-Domain Image Classification with ResNet-50 on Office-31

A PyTorch implementation of cross-domain image classification using a fine-tuned ResNet-50 on the [Office-31](https://faculty.cc.gatech.edu/~judy/domainadapt/) benchmark dataset. The model is trained on the **Webcam** domain and evaluated on the held-out **Amazon** and **DSLR** domains to measure how well it generalises across visual domains.

---

## Overview

Domain shift — where training and test data come from different distributions — is a common challenge in real-world computer vision. This project provides a simple baseline: train a strong pretrained model on one domain and measure how accuracy degrades when tested on others, without any domain adaptation.

| Domain | Role | Images |
|--------|------|--------|
| Webcam | Training + Validation (source) | ~795 |
| Amazon | Cross-domain test (target) | ~2,817 |
| DSLR | Cross-domain test (target) | ~498 |

All three domains share the same **31 object categories** (backpack, bike, calculator, keyboard, laptop, monitor, etc.).

---

## Requirements

- Python 3.8+
- PyTorch
- torchvision
- gdown

Install dependencies:

```bash
pip install torch torchvision gdown
```

The notebook is designed to run on **Google Colab** with GPU acceleration (recommended). The dataset and pretrained weights are downloaded automatically.

---

## Usage

Open `deep_learning.ipynb` in Google Colab and run all cells top to bottom. The notebook will:

1. Download the Office-31 dataset from Google Drive (~77 MB) and extract it automatically
2. Detect the correct archive format (zip or tar) and resolve the internal folder structure
3. Load all three domain datasets with ImageNet-standard preprocessing
4. Fine-tune a pretrained ResNet-50 on the Webcam training split
5. Report validation accuracy on the Webcam held-out split
6. Report cross-domain test accuracy on Amazon and DSLR

> **Note:** If you re-run Cell 0 after a failed attempt, clear the previous extraction first:
> ```python
> !rm -rf /content/office31
> ```

---

## Project Structure

```
deep_learning.ipynb     # Main notebook (all steps in one file)
README.md               # This file
```

---

## Pipeline

```
Cell 0  — Auto-download & extract Office-31, resolve domain paths
Cell 1  — Imports (torch, torchvision)
Cell 2  — Transforms: Resize 224×224, ToTensor, ImageNet normalisation
Cell 3  — Load datasets, 80/20 train-val split on Webcam, create DataLoaders
Cell 4  — Load pretrained ResNet-50, replace final FC layer for 31 classes
Cell 5  — Loss: CrossEntropyLoss | Optimizer: Adam (lr=1e-4)
Cell 6  — Training loop (100 epochs), prints loss and accuracy per epoch
Cell 7  — Validation accuracy on Webcam (source domain)
Cell 8  — Cross-domain test accuracy on Amazon
Cell 9  — Cross-domain test accuracy on DSLR
```

---

## Model Details

| Setting | Value |
|---------|-------|
| Architecture | ResNet-50 |
| Pretrained weights | ImageNet (torchvision default) |
| Final layer | `Linear(2048 → 31)` |
| Optimizer | Adam |
| Learning rate | 1e-4 |
| Batch size | 32 |
| Epochs | 100 |
| Input size | 224 × 224 |

---

## Dataset

**Office-31** is a standard domain adaptation benchmark containing 4,110 images across 31 categories collected from three distinct visual domains:

- **Amazon** — product images on white backgrounds from amazon.com
- **DSLR** — high-resolution photos taken with a DSLR camera in an office
- **Webcam** — lower-resolution images captured with a webcam in an office

The dataset is downloaded automatically from Google Drive. No manual setup required.

---

## Expected Results

Results will vary with training run, but a typical baseline (no domain adaptation) looks like:

| Evaluation | Expected Accuracy |
|------------|-------------------|
| Webcam → Webcam (val) | ~95–98% |
| Webcam → Amazon | ~50–65% |
| Webcam → DSLR | ~70–85% |

The drop in cross-domain accuracy illustrates the domain shift problem and motivates techniques like domain adaptation (DANN, CORAL, MMD, etc.).

---

## References

- Saenko et al., *Adapting Visual Category Models to New Domains*, ECCV 2010
- He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016
- [torchvision ResNet-50 docs](https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html)
