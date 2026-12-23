
import streamlit as st
import tensorflow as tf
import numpy as np
import json

from PIL import Image
from huggingface_hub import hf_hub_download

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
    "Klasifikasi gesture alfabet BISINDO "
    "menggunakan model MobileNetV3 dan ResNet50."
)

# ==============================
# REPOSITORY HUGGING FACE
# ==============================

REPO_ID = "dhwardsta/bisindo-alphabet-models"

# ==============================
# DOWNLOAD MODEL
# ==============================

@st.cache_resource
def load_models():

    mobilenet_path = hf_hub_download(
        repo_id=REPO_ID,
        filename="mobilenetv3_bisindo.keras"
    )

    resnet_path = hf_hub_download(
        repo_id=REPO_ID,
        filename="resnet50_bisindo.keras"
    )

    classes_path = hf_hub_download(
        repo_id=REPO_ID,
        filename="classes.json"
    )

    mobilenet = tf.keras.models.load_model(
        mobilenet_path
    )

    resnet = tf.keras.models.load_model(
        resnet_path
    )

    with open(classes_path, "r") as f:
        classes = json.load(f)

    return mobilenet, resnet, classes


try:
    mobilenet_model, resnet_model, classes = load_models()
    st.success("Kedua model berhasil dimuat!")

except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.stop()

# ==============================
# PILIH MODEL
# ==============================

selected_model = st.selectbox(
    "Pilih Model Klasifikasi",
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

    processed_image = image.resize((224, 224))

    image_array = np.array(
        processed_image,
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

    predicted_index = int(np.argmax(predictions))

    predicted_class = classes[predicted_index]

    confidence = float(
        predictions[predicted_index] * 100
    )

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
    # TOP 3 PREDIKSI
    # ==============================

    st.subheader("Top 3 Prediksi")

    top_indices = np.argsort(
        predictions
    )[-3:][::-1]

    for index in top_indices:

        label = classes[index]
        score = float(predictions[index])

        st.write(
            f"**{label}** — {score * 100:.2f}%"
        )

        st.progress(score)

# ==============================
# FOOTER
# ==============================

st.divider()

st.caption(
    "BISINDO Alphabet Gesture Classification | "
    "MobileNetV3 & ResNet50"
)
