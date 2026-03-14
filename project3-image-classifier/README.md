# Project 3 — Image Classifier

![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16-FF6F00?logo=tensorflow) ![Streamlit](https://img.shields.io/badge/Streamlit-1.37-FF4B4B) ![Python](https://img.shields.io/badge/Python-3.11-blue)

Dual-model image classification with ResNet50 and MobileNetV2, featuring top-5 predictions and model comparison.

## Architecture

```
Image Upload (JPEG/PNG/WebP)
        │
        ▼
PIL Image → Resize 224×224 → RGB Normalize
        │
        ├──► ResNet50 (ImageNet weights) ──► Top-5 Predictions
        │
        └──► MobileNetV2 (ImageNet weights) ──► Top-5 Predictions
                                                        │
                                                        ▼
                                          Confidence Progress Bars
                                          + Model Agreement Check
```

## Features

- Upload any image (JPEG, PNG, WebP, BMP)
- Single model or side-by-side comparison mode
- Top-5 predictions with confidence progress bars
- Model agreement / disagreement indicator
- Cached model loading (loads once, stays in memory)
- Image metadata display (dimensions, mode)

## Quick Start

```bash
cd project3-image-classifier
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
# Models download automatically on first run (~100MB)
```

## Model Comparison

| Model | Parameters | ImageNet Top-1 | ImageNet Top-5 | Inference (CPU) |
|-------|-----------|----------------|----------------|-----------------|
| ResNet50 | 25.6M | 74.9% | 92.1% | ~180ms |
| MobileNetV2 | 3.4M | 71.8% | 90.9% | ~60ms |

## Future Improvements

- Fine-tuning on custom datasets
- Real-time webcam classification
- Grad-CAM visualization (highlight what the model "sees")
- EfficientNet and Vision Transformer support
