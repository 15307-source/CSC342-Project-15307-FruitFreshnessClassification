
import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

st.set_page_config(page_title="Fruit Freshness Classifier", page_icon="🍎")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("models/trained_model.keras")

try:
    info = json.load(open("results/info.json"))
    model = load_model()
except Exception as e:
    st.error(f"Model files could not be loaded: {e}")
    st.stop()

st.title("🍎 Fruit Freshness Classification")
st.write("A custom CNN that classifies apples, bananas and oranges as fresh or rotten "
         "for quality control.")
predict_tab, about_tab, results_tab = st.tabs(["Predict", "Dataset and model", "Evaluation"])

with predict_tab:
    file = st.file_uploader("Upload a fruit image", type=["jpg", "jpeg", "png"])
    if file:
        try:
            img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
        except Exception:
            st.error("This file is not a valid image.")
        else:
            st.image(img, width=300)
            x = tf.image.resize(np.array(img), (info["size"], info["size"]))[None]
            probs = model.predict(x, verbose=0)[0]
            label = info["classes"][int(probs.argmax())]
            show = st.success if label.startswith("fresh") else st.error
            show(f"Prediction: {label} ({probs.max():.1%} confidence)")
            st.bar_chart(dict(zip(info["classes"], probs.tolist())))
            st.caption("The model only knows apples, bananas and oranges.")

with about_tab:
    st.write("Dataset: Fruits fresh and rotten for classification (Kaggle, sriramr).")
    st.write("Images per split:", info["split"])
    st.write("Model: 3 convolution blocks (32, 64, 128 filters), global average pooling, "
             "dense layer and softmax output.")
    st.image("results/samples.png")

with results_tab:
    best = info["best"]
    st.metric("Test accuracy", f"{info['test_accuracy']:.2%}")
    st.write(f"Selected model: **{best}**")
    st.table(info["comparison"])
    st.code(open("results/classification_report.txt").read())
    for f in [f"{best}_accuracy.png", f"{best}_loss.png", "confusion_matrix.png"]:
        st.image(f"results/{f}")
