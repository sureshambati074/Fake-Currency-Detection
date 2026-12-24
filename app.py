
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="CurrencyGuard | AI Detection",
    page_icon="💵",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# PROFESSIONAL DESIGN
# ==========================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background-color: #F4F7FB;
    color: #142541;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #101D35;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

/* Main headings */
.main-title {
    color: #142541 !important;
    font-size: 32px;
    font-weight: 800;
}

.subtitle {
    color: #68778D !important;
    font-size: 14px;
    margin-bottom: 25px;
}

/* Hero */
.hero {
    background: linear-gradient(120deg, #142541, #087F8C);
    padding: 35px;
    border-radius: 16px;
    margin-bottom: 25px;
}

.hero h1 {
    color: white !important;
    font-size: 32px;
    font-weight: 800;
}

.hero p {
    color: #E0F2F4 !important;
    font-size: 15px;
}

/* Markdown */
.stMarkdown h1,
.stMarkdown h2,
.stMarkdown h3,
.stMarkdown h4 {
    color: #142541 !important;
}

.stMarkdown p,
.stMarkdown li {
    color: #52627A !important;
}

/* Cards */
div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E4EAF2;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 0 2px 8px rgba(20,37,65,0.04);
}

div[data-testid="stMetricLabel"] {
    color: #68778D !important;
}

div[data-testid="stMetricValue"] {
    color: #142541 !important;
    font-weight: 700;
}

/* Buttons */
.stButton > button {
    background: #087F8C;
    color: white !important;
    border: none;
    border-radius: 8px;
    padding: 10px 22px;
    font-weight: 600;
    min-height: 45px;
}

.stButton > button:hover {
    background: #066B76;
    color: white !important;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: white;
    border: 1px dashed #AAB8CA;
    border-radius: 12px;
    padding: 15px;
}

[data-testid="stFileUploader"] label {
    color: #142541 !important;
}

/* Image */
[data-testid="stImage"] {
    border-radius: 12px;
}

/* Result panel */
.result-card {
    background: white;
    padding: 24px;
    border-radius: 14px;
    border: 1px solid #E4EAF2;
    margin-top: 15px;
}

.result-genuine {
    color: #087F5B !important;
    font-size: 25px;
    font-weight: 800;
}

.result-counterfeit {
    color: #C0392B !important;
    font-size: 25px;
    font-weight: 800;
}

/* Warning text */
.stAlert p {
    color: inherit !important;
}

/* Captions */
.stCaption {
    color: #68778D !important;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# MODEL CONFIGURATION
# ==========================================

MODEL_PATH = "models/currency_classifier.keras"

IMAGE_SIZE = (160, 160)

CLASS_NAMES = ["Counterfeit", "Genuine"]


# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    return tf.keras.models.load_model(MODEL_PATH)


# ==========================================
# PREDICTION FUNCTION
# ==========================================

def predict_currency(image, model):

    image = image.convert("RGB")
    image = image.resize(IMAGE_SIZE)

    image_array = np.array(
        image,
        dtype=np.float32
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    # IMPORTANT:
    # preprocess_input is already included
    # inside the trained model.
    # Therefore, do not preprocess again here.

    prediction = model.predict(
        image_array,
        verbose=0
    )[0][0]

    # Sigmoid output:
    # 0 = Counterfeit
    # 1 = Genuine

    if prediction >= 0.5:

        result = "Genuine"
        confidence = float(prediction) * 100

    else:

        result = "Counterfeit"
        confidence = (1 - float(prediction)) * 100

    return result, confidence


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("# 💵 CurrencyGuard")

    st.caption("AI-POWERED CURRENCY CLASSIFICATION")

    st.divider()

    st.markdown("### Model Information")

    st.markdown("**Architecture:** MobileNetV2")
    st.markdown("**Task:** Binary Classification")
    st.markdown("**Classes:** Genuine / Counterfeit")
    st.markdown("**Input Size:** 160 × 160")

    st.divider()

    st.markdown("### Supported Images")

    st.markdown("- JPG")
    st.markdown("- JPEG")
    st.markdown("- PNG")

    st.divider()

    st.caption("Academic Deep Learning Project")


# ==========================================
# MAIN DASHBOARD
# ==========================================

st.markdown("""
<div class="hero">
    <h1>AI Currency Detection System</h1>
    <p>
    Analyze Indian currency images using a deep learning model.
    Upload a banknote image to receive a model-generated
    Genuine or Counterfeit classification.
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="main-title">Currency Analysis Dashboard</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Upload an image and analyze it using the trained MobileNetV2 model.</div>',
    unsafe_allow_html=True
)


# ==========================================
# OVERVIEW METRICS
# ==========================================

c1, c2, c3 = st.columns(3)

c1.metric("Model Architecture", "MobileNetV2")
c2.metric("Classification Classes", "2")
c3.metric("Input Resolution", "160 × 160")

st.divider()


# ==========================================
# IMAGE UPLOAD AND PREVIEW
# ==========================================

st.markdown("### 📤 Upload Currency Image")

left_col, right_col = st.columns([1, 1])

with left_col:

    uploaded_file = st.file_uploader(
        "Choose a currency image",
        type=["jpg", "jpeg", "png"],
        help="Upload a clear image of an Indian banknote."
    )

    st.info(
        "For better model input, upload a clear image "
        "with the currency note visible."
    )


with right_col:

    if uploaded_file is not None:

        try:

            image = Image.open(uploaded_file)

            st.markdown("### Image Preview")

            st.image(
                image,
                caption="Uploaded Currency Image",
                use_container_width=True
            )

        except Exception:

            st.error("Unable to read the uploaded image.")
            image = None

    else:

        image = None

        st.markdown("### Image Preview")

        st.markdown(
            """
            <div style="
                background:#FFFFFF;
                border:1px dashed #AAB8CA;
                border-radius:12px;
                padding:65px 20px;
                text-align:center;
                color:#68778D;
            ">
                <h2>💵</h2>
                <p>Your uploaded currency image will appear here.</p>
            </div>
            """,
            unsafe_allow_html=True
        )


# ==========================================
# CURRENCY PREDICTION
# ==========================================

if uploaded_file is not None and image is not None:

    st.divider()

    st.markdown("### 🔍 Currency Classification")

    if st.button(
        "Detect Currency",
        type="primary",
        use_container_width=True
    ):

        try:

            with st.spinner(
                "Loading model and analyzing image..."
            ):

                model = load_model()

                result, confidence = predict_currency(
                    image,
                    model
                )

            st.markdown("### Prediction Results")

            result_col, confidence_col = st.columns(2)

            with result_col:

                if result == "Genuine":

                    st.success(
                        "Model Prediction: Genuine"
                    )

                else:

                    st.error(
                        "Model Prediction: Counterfeit"
                    )

            with confidence_col:

                st.metric(
                    "Model Confidence",
                    f"{confidence:.2f}%"
                )

            st.progress(
                float(max(0, min(confidence / 100, 1)))
            )

            st.caption(
                "Confidence represents the model's predicted class score. "
                "It is not a verified probability of authenticity."
            )

        except Exception as error:

            st.error(
                f"Prediction failed: {error}"
            )


# ==========================================
# EDUCATIONAL DISCLAIMER
# ==========================================

st.divider()

st.warning(
    "Educational prototype only. This system cannot authenticate "
    "banknotes or replace official bank or government verification."
)

st.caption(
    "CurrencyGuard | Deep Learning-Based Fake Currency Detection"
)
