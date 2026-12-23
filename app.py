
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Page configuration
st.set_page_config(
    page_title="Fake Currency Detection",
    page_icon="💵",
    layout="centered"
)

# Model configuration
MODEL_PATH = "models/currency_classifier.keras"
IMAGE_SIZE = (160, 160)
CLASS_NAMES = ["Counterfeit", "Genuine"]

# Load model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

# Prediction function
def predict_currency(image, model):
    image = image.convert("RGB")
    image = image.resize(IMAGE_SIZE)

    image_array = np.array(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)
    image_array = preprocess_input(image_array)

    prediction = model.predict(image_array, verbose=0)[0]

    predicted_index = int(np.argmax(prediction))
    confidence = float(prediction[predicted_index]) * 100

    return CLASS_NAMES[predicted_index], confidence

# Application UI
st.title("💵 Fake Currency Detection System")

st.write(
    "Upload an Indian currency image to classify it "
    "as Genuine or Counterfeit using a deep learning model."
)

st.warning(
    "Educational prototype only. This system cannot "
    "authenticate banknotes or replace official verification."
)

uploaded_file = st.file_uploader(
    "Upload currency image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)

    st.subheader("Uploaded Currency Image")
    st.image(image, caption="Uploaded image", width=300)

    if st.button("Detect Currency", type="primary"):
        try:
            model = load_model()

            with st.spinner("Analyzing image..."):
                result, confidence = predict_currency(image, model)

            st.subheader("Prediction Result")

            if result == "Genuine":
                st.success("Prediction: Genuine")
            else:
                st.error("Prediction: Counterfeit")

            st.metric("Model Confidence", f"{confidence:.2f}%")

            st.caption(
                "Confidence is the model's predicted class score, "
                "not a verified probability of authenticity."
            )

        except Exception as error:
            st.error(f"Prediction failed: {error}")
