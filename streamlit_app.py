import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image

MODEL_PATH = "dataset/model.h5"
IMG_SIZE = 224

CLASS_NAMES = [
    "Tomato Early Blight",
    "Tomato Healthy",
    "Tomato Late Blight"
]

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

st.title("AI Crop Disease Detection 🌱")
st.write("Upload a tomato leaf image")

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded Image", use_column_width=True)

    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)[0]
    class_index = np.argmax(prediction)
    confidence = prediction[class_index] * 100

    st.subheader("Prediction")
    st.write(CLASS_NAMES[class_index])
    st.write(f"Confidence: {confidence:.2f}%")
