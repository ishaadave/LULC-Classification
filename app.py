import streamlit as st
import torch
import rasterio
import numpy as np
import pandas as pd
import tempfile
import plotly.express as px
import matplotlib.pyplot as plt

from model import LULCCNN
from dataset_loader import classes


# ---------------------------
# PAGE CONFIG
# ---------------------------
st.set_page_config(
    page_title="LULC AI Dashboard",
    page_icon="🌍",
    layout="wide"
)


# ---------------------------
# HEADER
# ---------------------------
st.markdown("""
<div style="text-align:center; padding:20px;">
    <h1>🌍 Land Use / Land Cover Classification Dashboard</h1>
    <h4>AI-powered Multispectral Satellite Image Classification</h4>
    <p>
        Built using <b>PyTorch</b>, <b>Streamlit</b>, and
        <b>Sentinel-2 EuroSAT Dataset</b>
    </p>
</div>
""", unsafe_allow_html=True)

st.divider()


# ---------------------------
# DEVICE
# ---------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------
# LOAD MODEL
# ---------------------------
@st.cache_resource
def load_model():
    model = LULCCNN(num_classes=len(classes)).to(device)
    model.load_state_dict(
        torch.load("lulc_model.pth", map_location=device)
    )
    model.eval()
    return model


model = load_model()


# ---------------------------
# TABS
# ---------------------------
tab1, tab2 = st.tabs(["📌 Prediction", "📡 Spectral Analysis"])


uploaded_file = None
image = None
probs = None


# =========================================================
# TAB 1 — PREDICTION
# =========================================================
with tab1:

    st.title("🌍 Land Use / Land Cover Classification")

    uploaded_file = st.file_uploader(
        "Upload Sentinel-2 TIFF image",
        type=["tif"]
    )

    if uploaded_file:

        with st.spinner("Processing image..."):

            with tempfile.NamedTemporaryFile(delete=False, suffix=".tif") as tmp:
                tmp.write(uploaded_file.read())
                temp_path = tmp.name

            with rasterio.open(temp_path) as src:
                image = src.read().astype("float32")

            image = image / 10000.0
            image = np.clip(image, 0, 1)

            image_tensor = torch.tensor(image).unsqueeze(0).to(device)

            with torch.no_grad():
                output = model(image_tensor)
                probs = torch.softmax(output, dim=1).cpu().numpy()[0]

        # Prediction
        pred_idx = np.argmax(probs)
        pred_class = classes[pred_idx]
        confidence = float(probs[pred_idx]) * 100

        # Metrics
        col1, col2, col3 = st.columns(3)

        col1.metric("Predicted Class", pred_class)
        col2.metric("Confidence", f"{confidence:.2f}%")
        col3.metric("Model Accuracy", "96.52%")

        st.divider()

        # Image + Prediction
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("🖼 RGB Composite")

            rgb = image[[3, 2, 1], :, :]
            rgb = np.transpose(rgb, (1, 2, 0))

            st.image(rgb, clamp=True)

        with col2:
            st.subheader("📌 Prediction")

            if confidence > 90:
                st.success(pred_class)
            elif confidence > 60:
                st.warning(pred_class)
            else:
                st.error(pred_class)

            st.write(f"Confidence: **{confidence:.2f}%**")

        st.divider()

        # Top 3 Predictions
        st.subheader("📊 Top Predictions")

        top3_idx = np.argsort(probs)[::-1][:3]

        df_top3 = pd.DataFrame({
            "Class": [classes[i] for i in top3_idx],
            "Probability (%)": [float(probs[i]) * 100 for i in top3_idx]
        })

        st.dataframe(df_top3, use_container_width=True)

        # Probability Chart
        st.subheader("📈 Class Probability Distribution")

        df_all = pd.DataFrame({
            "Class": classes,
            "Probability": probs * 100
        })

        fig = px.bar(
            df_all,
            x="Class",
            y="Probability",
            text="Probability"
        )

        fig.update_layout(
            xaxis_tickangle=-45,
            height=450
        )

        st.plotly_chart(fig, use_container_width=True)


# =========================================================
# TAB 2 — SPECTRAL ANALYSIS
# =========================================================
with tab2:

    st.title("📡 Spectral Analysis")

    if image is not None:

        # ---------------------------
        # BAND VIEWER
        # ---------------------------
        st.subheader("🛰 Band Viewer")

        selected_band = st.slider(
            "Select Band (1-13)",
            min_value=1,
            max_value=13,
            value=4
        )

        band_img = image[selected_band - 1]

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(band_img, cmap="gray")
        ax.set_title(f"Band {selected_band}")
        ax.axis("off")

        st.pyplot(fig)

        st.divider()

        # ---------------------------
        # NDVI
        # ---------------------------
        st.subheader("🌱 NDVI Visualization")

        # Sentinel-2:
        # Band 8 = NIR
        # Band 4 = Red
        nir = image[7]
        red = image[3]

        ndvi = (nir - red) / (nir + red + 1e-6)

        fig, ax = plt.subplots(figsize=(6, 6))
        ndvi_plot = ax.imshow(ndvi, cmap="RdYlGn")
        ax.set_title("NDVI Map")
        ax.axis("off")

        plt.colorbar(ndvi_plot)

        st.pyplot(fig)

        st.info("""
NDVI Interpretation:
- High (Green) → Healthy vegetation
- Medium (Yellow) → Sparse vegetation
- Low (Red) → Urban / Water / Bare land
""")

    else:
        st.warning("Upload an image first in the Prediction tab.")


# ---------------------------
# FOOTER
# ---------------------------
st.divider()

st.markdown("""
<div style="text-align:center; padding:15px;">
    <p>© 2026 LULC AI Dashboard. All Rights Reserved.</p>
    <p>
        Developed by <b>Isha Dave</b> and <b>Shubh Vachhani</b>
    </p>
    <p>
        Powered by Deep Learning • Remote Sensing • Computer Vision
    </p>
</div>
""", unsafe_allow_html=True)
