import json
from pathlib import Path
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

from gradcam import generate_gradcam

st.set_page_config(
    page_title="Gundam Kit Classifier | MobileNetV2 vs ResNet50",
    page_icon="🤖",
    layout="wide",
)

# Palet light brown & nude
st.markdown(
    """
    <style>
        .stApp { background-color: #FAF6F2; color: #3B2F2F; }
        .metric-card {
            background-color: #EFE5DC;
            border: 1px solid #D8C3B0;
            border-radius: 12px;
            padding: 16px;
            margin-bottom: 12px;
        }
        h1, h2, h3 { color: #5C4332; }
        label, .stFileUploader label, .stSlider label, .stFileUploader small {
    color: #3B2F2F !important;
}
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
CLASSES = ["gundam_federation", "parts_other", "zeon_zaku_mecha"]


@st.cache_resource
def load_models():
    mobilenet = tf.keras.models.load_model(MODEL_DIR / "mobilenetv2_gundam_best.keras", compile=False)
    resnet = tf.keras.models.load_model(MODEL_DIR / "resnet50_gundam_best.keras", compile=False)
    return mobilenet, resnet


st.title("Klasifikasi Model Kit Gundam: MobileNetV2 vs. ResNet50")
st.caption("Visualisasi prediksi & Explainable AI (Grad-CAM) — Final Exam UAP Informatika UMM")

metrics_path = MODEL_DIR / "metrics_summary.json"
if metrics_path.exists():
    summary = json.loads(metrics_path.read_text())
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f"<div class='metric-card'><b>MobileNetV2</b><br>"
            f"Test Acc: {summary['MobileNetV2']['test_accuracy']} | "
            f"F1-Macro: {summary['MobileNetV2']['f1_macro']} | "
            f"{summary['MobileNetV2']['infer_ms_per_img']} ms/img</div>",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"<div class='metric-card'><b>ResNet50</b><br>"
            f"Test Acc: {summary['ResNet50']['test_accuracy']} | "
            f"F1-Macro: {summary['ResNet50']['f1_macro']} | "
            f"{summary['ResNet50']['infer_ms_per_img']} ms/img</div>",
            unsafe_allow_html=True,
        )

uploaded = st.file_uploader("Unggah foto model kit Gundam (.jpg / .png)", type=["jpg", "jpeg", "png"])
alpha = st.slider("Intensitas Overlay Grad-CAM", 0.1, 0.8, 0.42, 0.02)

if uploaded:
    img = Image.open(uploaded).convert("RGB")
    mobilenet, resnet = load_models()

    arr = np.expand_dims(np.asarray(img.resize((224, 224)), dtype=np.float32), axis=0)
    prob_m = mobilenet.predict(tf.keras.applications.mobilenet_v2.preprocess_input(arr.copy()), verbose=0)[0]
    prob_r = resnet.predict(tf.keras.applications.resnet50.preprocess_input(arr.copy()), verbose=0)[0]

    col_img, col_m, col_r = st.columns(3)
    with col_img:
        st.subheader("Input Asli")
        st.image(img, use_container_width=True)

    with col_m:
        pred_m = int(np.argmax(prob_m))
        cam_m, _ = generate_gradcam(mobilenet, img, tf.keras.applications.mobilenet_v2.preprocess_input, pred_m, alpha)
        st.subheader("MobileNetV2 + Grad-CAM")
        st.write(f"Prediksi: **{CLASSES[pred_m]}** ({prob_m[pred_m]:.2%})")
        st.image(cam_m, use_container_width=True)

    with col_r:
        pred_r = int(np.argmax(prob_r))
        cam_r, _ = generate_gradcam(resnet, img, tf.keras.applications.resnet50.preprocess_input, pred_r, alpha)
        st.subheader("ResNet50 + Grad-CAM")
        st.write(f"Prediksi: **{CLASSES[pred_r]}** ({prob_r[pred_r]:.2%})")
        st.image(cam_r, use_container_width=True)