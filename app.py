"""
app.py
------
Streamlit web app for the MNIST Handwritten Digit Recognizer.

Features:
    - Draw a digit on a canvas OR upload an image
    - Preprocess it the same way the model was trained (28x28, grayscale, normalized)
    - Run it through the trained model (model.h5)
    - Show the predicted digit + confidence + full probability chart

Run:
    streamlit run app.py
"""

import numpy as np
import streamlit as st
from PIL import Image, ImageOps
import matplotlib.pyplot as plt

st.set_page_config(page_title="MNIST Digit Recognizer", page_icon="🔢", layout="centered")


# ---------------------------------------------------------------------
# Model loading (cached so it only loads once per session)
# ---------------------------------------------------------------------
@st.cache_resource
def load_model():
    from tensorflow import keras
    try:
        return keras.models.load_model("model.h5")
    except Exception:
        return None


model = load_model()


# ---------------------------------------------------------------------
# Preprocessing: raw image -> 784-length normalized vector
# ---------------------------------------------------------------------
def preprocess(img: Image.Image) -> np.ndarray:
    img = img.convert("L")          # grayscale
    img = img.resize((28, 28))      # resize to 28x28

    arr = np.array(img).astype("float32")

    # MNIST convention: white digit on black background.
    # If the image is mostly bright (e.g. black pen on white paper),
    # invert it so it matches what the model was trained on.
    if arr.mean() > 127:
        arr = 255.0 - arr

    arr = arr / 255.0               # normalize to [0, 1]
    flat = arr.reshape(1, 784)      # flatten 28x28 -> 784
    return arr, flat


def predict_digit(flat_vector: np.ndarray):
    probabilities = model.predict(flat_vector, verbose=0)[0]
    digit = int(np.argmax(probabilities))
    confidence = float(np.max(probabilities)) * 100
    return digit, confidence, probabilities


# ---------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------
st.title("🔢 MNIST Handwritten Digit Recognizer")
st.write(
    "Draw a digit (0–9) on the canvas below, or upload an image, "
    "and the neural network will predict which digit it is."
)

if model is None:
    st.error(
        "⚠️ Could not find a trained model at `model.h5`. "
        "Run `python train.py` first to train and save the model, "
        "then restart this app."
    )
    st.stop()

tab_draw, tab_upload = st.tabs(["✏️ Draw a digit", "📁 Upload an image"])

input_image = None

# ---- Tab 1: Draw ----
with tab_draw:
    try:
        from streamlit_drawable_canvas import st_canvas

        st.caption("Draw a single digit using your mouse or touchscreen, then click Predict.")
        canvas_result = st_canvas(
            fill_color="black",
            stroke_width=18,
            stroke_color="white",
            background_color="black",
            height=280,
            width=280,
            drawing_mode="freedraw",
            key="canvas",
        )

        if canvas_result.image_data is not None:
            canvas_img = Image.fromarray(
                (canvas_result.image_data[:, :, :3]).astype("uint8")
            )
            if canvas_img.getbbox() is not None:  # not blank
                input_image = canvas_img

    except ImportError:
        st.warning(
            "The drawing canvas requires the `streamlit-drawable-canvas` package.\n\n"
            "Install it with:\n```\npip install streamlit-drawable-canvas\n```\n"
            "Then restart the app. In the meantime, use the **Upload an image** tab."
        )

# ---- Tab 2: Upload ----
with tab_upload:
    uploaded_file = st.file_uploader(
        "Upload an image of a handwritten digit (png/jpg)", type=["png", "jpg", "jpeg"]
    )
    if uploaded_file is not None:
        input_image = Image.open(uploaded_file)
        st.image(input_image, caption="Uploaded image", width=150)

st.divider()

if st.button("🔍 Predict", type="primary", use_container_width=True):
    if input_image is None:
        st.warning("Please draw a digit or upload an image first.")
    else:
        processed_28x28, flat_vector = preprocess(input_image)
        digit, confidence, probabilities = predict_digit(flat_vector)

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Model input (28×28)")
            st.image(processed_28x28, width=150, clamp=True)

        with col2:
            st.subheader("Prediction")
            st.metric("Predicted Digit", digit)
            st.metric("Confidence", f"{confidence:.1f}%")

        st.subheader("Probability for each digit")
        fig, ax = plt.subplots(figsize=(6, 3))
        bars = ax.bar(range(10), probabilities * 100, color="#636EFA")
        bars[digit].set_color("#EF553B")
        ax.set_xticks(range(10))
        ax.set_xlabel("Digit")
        ax.set_ylabel("Probability (%)")
        ax.set_ylim(0, 100)
        st.pyplot(fig)

st.divider()
st.caption(
    "Model: Dense(128, ReLU) → Dense(64, ReLU) → Dense(10, Softmax), "
    "trained on the MNIST dataset (60,000 training / 10,000 test images)."
)
