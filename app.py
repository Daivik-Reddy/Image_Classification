"""A small Streamlit front end for CIFAR-10 models."""
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import requests
import streamlit as st
import tensorflow as tf
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
LABELS = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

st.set_page_config(page_title="CIFAR-10 Picture Guesser", page_icon="🖼️")
st.title("🖼️ CIFAR-10 Picture Guesser")
st.write("Choose a trained model, give it a picture, and see its best guess.")

choice = st.selectbox("Which model?", ["cnn", "resnet50"])
model_path = ROOT / "models" / f"{choice}.keras"

if not model_path.exists():
    st.info(f"I cannot find `{model_path.name}` yet. Train it first using the command in README.md.")
    st.stop()


@st.cache_resource
def load_model(path):
    return tf.keras.models.load_model(path)


model = load_model(str(model_path))
upload = st.file_uploader("Or choose a picture from your computer", type=["jpg", "jpeg", "png", "webp"])
image_url = st.text_input("Or paste a direct picture URL (starts with http:// or https://)")
image = None

if upload is not None:
    try:
        image = Image.open(upload).convert("RGB")
    except (UnidentifiedImageError, OSError):
        st.error("That file does not look like a picture I can open.")
elif image_url.strip():
    parsed = urlparse(image_url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        st.error("Please paste a complete http or https picture URL.")
    else:
        try:
            response = requests.get(image_url.strip(), timeout=15, headers={"User-Agent": "CIFAR10-learning-demo"})
            response.raise_for_status()
            if len(response.content) > 10_000_000:
                st.error("That picture is over 10 MB. Please choose a smaller one.")
            else:
                image = Image.open(__import__("io").BytesIO(response.content)).convert("RGB")
        except (requests.RequestException, UnidentifiedImageError, OSError):
            st.error("I could not download or open that picture. Try an image URL or upload a file instead.")

if image is not None:
    st.image(image, caption="Your picture", width=320)
    if st.button("Classify"):
        pixels = np.asarray(image.resize((32, 32)), dtype=np.float32)[None, ...]
        probabilities = model.predict(pixels, verbose=0)[0]
        best = int(np.argmax(probabilities))
        st.subheader(f"My best guess: {LABELS[best]}")
        st.write(f"The model's confidence for this guess: {probabilities[best]:.1%}")
        st.caption("This model only knows CIFAR-10's ten labels. Confidence is not proof that the guess is right.")

