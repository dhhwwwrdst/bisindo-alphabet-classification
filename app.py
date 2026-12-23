
import streamlit as st
import tensorflow as tf
import numpy as np
import json

from PIL import Image
from pathlib import Path

# ==============================
# KONFIGURASI HALAMAN
# ==============================

st.set_page_config(
    page_title="BISINDO Alphabet Classification",
    page_icon="🤟",
    layout="wide"
)

st.title("BISINDO Alphabet Classification")

st.write(
    "Aplikasi klasifikasi gesture alfabet BISINDO "
    "menggunakan MobileNetV3 dan ResNet50."
)

# ==============================
# LOAD LABEL KELAS
# ==============================

BASE_DIR = Path(__file__).parent

with open(BASE_DIR / "models" / "classes.json", "r") as f:
    classes = json.load(f)

# ==============================
# LOAD MODEL
# ==============================

@st.cache_resource
def load_models():

    mobilenet = tf.keras.models.load_model(
        BASE_DIR / "models" / "mobilenetv3_bisindo.keras"
    )

    resnet = tf.keras.models.load_model(
        BASE_DIR / "models" / "resnet50_bisindo.keras"
    )

    return mobilenet, resnet


try:
    mobilenet_model, resnet_model = load_models()
    st.success("Model berhasil dimuat.")

except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.stop()

# ==============================
# PILIH MODEL
# ==============================

selected_model = st.selectbox(
    "Pilih Model:",
    ["MobileNetV3", "ResNet50"]
)

if selected_model == "MobileNetV3":
    model = mobilenet_model

else:
    model = resnet_model

# ==============================
# UPLOAD GAMBAR
# ==============================

uploaded_file = st.file_uploader(
    "Upload gambar gesture alfabet BISINDO",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Gambar Input")
        st.image(
            image,
            caption="Gambar gesture yang diunggah",
            use_container_width=True
        )

    # ==============================
    # PREPROCESSING
    # ==============================

    image = image.resize((224, 224))

    image_array = np.array(
        image,
        dtype=np.float32
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    # ==============================
    # PREDIKSI
    # ==============================

    with st.spinner("Melakukan klasifikasi..."):

        predictions = model.predict(
            image_array,
            verbose=0
        )[0]

    predicted_index = np.argmax(predictions)

    predicted_class = classes[predicted_index]

    confidence = predictions[predicted_index] * 100

    # ==============================
    # HASIL PREDIKSI
    # ==============================

    with col2:

        st.subheader("Hasil Klasifikasi")

        st.metric(
            "Prediksi Alfabet",
            predicted_class
        )

        st.metric(
            "Confidence Score",
            f"{confidence:.2f}%"
        )

    # ==============================
    # TOP 3 PREDICTION
    # ==============================

    st.subheader("Top 3 Prediksi")

    top_indices = np.argsort(
        predictions
    )[-3:][::-1]

    for index in top_indices:

        label = classes[index]

        score = predictions[index] * 100

        st.write(
            f"**{label}** — {score:.2f}%"
        )

        st.progress(float(predictions[index]))

else:

    st.info(
        "Silakan upload gambar gesture tangan "
        "untuk memulai klasifikasi."
    )

# ==============================
# FOOTER
# ==============================

st.divider()

st.caption(
    "BISINDO Alphabet Gesture Classification | "
    "MobileNetV3 & ResNet50"
)
