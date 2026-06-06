# app.py
# Streamlit interface: upload image → segmentation + Grad-CAM

import streamlit as st
import numpy as np
import cv2
from PIL import Image
import tempfile

from config import cfg
from predict import load_model, predict_image
from utils.gradcam import apply_heatmap

# ── Page config ───────────────────────────────────────
st.set_page_config(
    page_title="Solar Panel Segmentation",
    page_icon="☀️",
    layout="wide"
)

st.title("☀️ Solar Panel Region Segmentation")
st.markdown(
    "Upload a drone or aerial image. The model will segment solar panels "
    "and explain what it focused on using Grad-CAM."
)

# ── Load model (cached so it only loads once) ─────────
@st.cache_resource
def get_model():
    return load_model()

model = get_model()

# ── File uploader ─────────────────────────────────────
uploaded_file = st.file_uploader(
    "Upload a drone image", type=["jpg", "jpeg", "png", "bmp"]
)

if uploaded_file is not None:
    # Convert uploaded bytes to numpy array
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image_bgr  = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    image_rgb  = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    orig_h, orig_w = image_rgb.shape[:2]

    st.subheader("Input image")
    st.image(image_rgb, use_column_width=True)

    with st.spinner("Running segmentation..."):
        # ✅ FIXED: Create temp file properly
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            cv2.imwrite(tmp.name, image_bgr)
            temp_path = tmp.name
        
        # Run prediction
        image_rgb_out, pred_mask, gradcam_overlay = predict_image(temp_path, model)
        
        # Clean up temp file
        import os
        os.unlink(temp_path)

    # ── Results layout ────────────────────────────────
    col1, col2, col3 = st.columns(3)

    # Mask overlay (green on detected panels)
    overlay = image_rgb_out.copy()
    overlay[pred_mask > 0] = (0, 200, 80)
    blended = cv2.addWeighted(image_rgb_out, 0.6, overlay, 0.4, 0)

    with col1:
        st.subheader("Segmentation overlay")
        st.image(blended, use_column_width=True)

    with col2:
        st.subheader("Binary mask")
        st.image(pred_mask, use_column_width=True, clamp=True)

    with col3:
        st.subheader("Grad-CAM heatmap")
        st.image(gradcam_overlay, use_column_width=True)

    # ── Coverage statistics ───────────────────────────
    st.subheader("Panel statistics")
    total_pixels  = pred_mask.size
    panel_pixels  = (pred_mask > 0).sum()
    coverage_pct  = panel_pixels / total_pixels * 100

    metric_col1, metric_col2, metric_col3 = st.columns(3)
    metric_col1.metric("Total pixels", f"{total_pixels:,}")
    metric_col2.metric("Panel pixels", f"{panel_pixels:,}")
    metric_col3.metric("Coverage", f"{coverage_pct:.1f}%")

    # ── Explanation section ───────────────────────────
    with st.expander("What do these outputs mean?"):
        st.markdown("""
        **Segmentation overlay**: Green regions show where the model detected solar panels.

        **Binary mask**: White = solar panel, Black = background.

        **Grad-CAM heatmap**: Red/yellow areas show where the model paid the most
        attention when making its prediction. This is the *explainability* output —
        it tells you *why* the model predicted what it did.
        """)