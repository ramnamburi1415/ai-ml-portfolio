"""
app.py — Streamlit Image Classifier
Models: ResNet50 and MobileNetV2 (ImageNet, 1000 classes)
Run:   streamlit run app.py
"""

from __future__ import annotations

import io
import time
from functools import lru_cache
from typing import NamedTuple

import numpy as np
import streamlit as st
from PIL import Image

# ── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Image Classifier",
    page_icon="🖼️",
    layout="wide",
)

# ── Types ───────────────────────────────────────────────────────────────────
class Prediction(NamedTuple):
    label: str
    confidence: float


class ModelResult(NamedTuple):
    model_name: str
    predictions: list[Prediction]
    inference_ms: float


# ── Cached model loaders ────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading ResNet50...")
def load_resnet50():
    from tensorflow.keras.applications import ResNet50
    from tensorflow.keras.applications.resnet50 import preprocess_input, decode_predictions
    model = ResNet50(weights="imagenet")
    return model, preprocess_input, decode_predictions


@st.cache_resource(show_spinner="Loading MobileNetV2...")
def load_mobilenet():
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions
    model = MobileNetV2(weights="imagenet")
    return model, preprocess_input, decode_predictions


# ── Inference ────────────────────────────────────────────────────────────────
def preprocess_image(img: Image.Image, target_size: tuple[int, int]) -> np.ndarray:
    """Resize, convert to RGB, expand dims."""
    img_resized = img.convert("RGB").resize(target_size)
    arr = np.array(img_resized, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


def run_inference(model_name: str, img: Image.Image) -> ModelResult:
    """Run a single model inference and return top-5 predictions.

    Args:
        model_name: "ResNet50" or "MobileNetV2"
        img:        PIL Image to classify.

    Returns:
        ModelResult with model name, top-5 predictions, and inference time.
    """
    if model_name == "ResNet50":
        model, preprocess, decode = load_resnet50()
        target = (224, 224)
    else:
        model, preprocess, decode = load_mobilenet()
        target = (224, 224)

    x = preprocess_image(img, target)
    x = preprocess(x)

    start = time.perf_counter()
    preds = model.predict(x, verbose=0)
    elapsed = (time.perf_counter() - start) * 1000

    decoded = decode(preds, top=5)[0]
    predictions = [
        Prediction(label=label.replace("_", " ").title(), confidence=float(score))
        for (_, label, score) in decoded
    ]
    return ModelResult(model_name=model_name, predictions=predictions, inference_ms=elapsed)


# ── UI ───────────────────────────────────────────────────────────────────────
st.title("🖼️ Image Classifier")
st.markdown("Upload an image and get top-5 ImageNet predictions from **ResNet50** and **MobileNetV2**.")

# Sidebar — model selector
with st.sidebar:
    st.header("Settings")
    mode = st.radio(
        "Mode",
        ["Single Model", "Compare Both Models"],
        help="Compare runs both models side by side",
    )
    selected_model = None
    if mode == "Single Model":
        selected_model = st.selectbox("Model", ["ResNet50", "MobileNetV2"])

    st.divider()
    st.markdown(
        """
**About the models**

| Model | Params | Top-1 Acc |
|-------|--------|-----------|
| ResNet50 | 25M | 74.9% |
| MobileNetV2 | 3.4M | 71.8% |

Both trained on ImageNet (1,000 classes).
        """
    )

# File uploader
uploaded = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png", "webp", "bmp"],
    help="Supports JPEG, PNG, WebP, BMP",
)

if not uploaded:
    st.info("⬆️ Upload an image to classify it.")
    st.stop()

# Display image
img = Image.open(io.BytesIO(uploaded.read()))
col_img, col_meta = st.columns([1, 1])
with col_img:
    st.image(img, caption=uploaded.name, use_container_width=True)
with col_meta:
    st.markdown("**Image Info**")
    st.write(f"- Size: {img.width} × {img.height} px")
    st.write(f"- Mode: {img.mode}")
    st.write(f"- File: {uploaded.name}")

st.divider()

# Run inference
if mode == "Compare Both Models":
    models_to_run = ["ResNet50", "MobileNetV2"]
else:
    models_to_run = [selected_model]

results: list[ModelResult] = []
with st.spinner("Running inference..."):
    for m in models_to_run:
        results.append(run_inference(m, img))

# Display results
if len(results) == 1:
    res = results[0]
    st.subheader(f"Results — {res.model_name} ({res.inference_ms:.0f} ms)")
    for pred in res.predictions:
        st.markdown(f"**{pred.label}**")
        st.progress(pred.confidence, text=f"{pred.confidence:.1%}")
else:
    col1, col2 = st.columns(2)
    for col, res in zip([col1, col2], results):
        with col:
            st.subheader(f"{res.model_name}")
            st.caption(f"Inference: {res.inference_ms:.0f} ms")
            for pred in res.predictions:
                st.markdown(f"**{pred.label}**")
                st.progress(pred.confidence, text=f"{pred.confidence:.1%}")

    # Agreement check
    top1_a = results[0].predictions[0].label
    top1_b = results[1].predictions[0].label
    if top1_a == top1_b:
        st.success(f"Both models agree: **{top1_a}**")
    else:
        st.warning(f"Models disagree — ResNet50: **{top1_a}** | MobileNetV2: **{top1_b}**")
