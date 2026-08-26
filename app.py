import streamlit as st
import numpy as np
import json
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from PIL import Image

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Waste Classifier AI",
    page_icon="♻️",
    layout="centered"
)

# ---------------- LOAD MODEL (cached so it loads only once) ----------------
@st.cache_resource
def load_trained_model():
    model = load_model("waste_classifier_model.h5")
    with open("class_indices.json") as f:
        class_indices = json.load(f)
    # invert dict: {0: "cardboard", 1: "glass", ...}
    idx_to_class = {v: k for k, v in class_indices.items()}
    return model, idx_to_class

model, idx_to_class = load_trained_model()

# Suggested disposal tips per class
DISPOSAL_TIPS = {
    "cardboard": "Recycle bin (Paper/Cardboard) 📦",
    "glass": "Glass recycling bin 🍾",
    "metal": "Metal recycling bin 🥫",
    "paper": "Paper recycling bin 📄",
    "plastic": "Plastic recycling bin ♻️",
    "trash": "General waste bin 🗑️"
}

# ---------------- SIDEBAR / TABS ----------------
st.title("♻️ Waste Classification AI")
st.write("An AI-powered app that identifies waste type from an image and suggests the correct recycling bin.")

tab1, tab2 = st.tabs(["🏠 Classify Waste", "ℹ️ About the Project"])

# ---------------- TAB 1: MAIN APP ----------------
with tab1:
    st.subheader("Upload an image of a waste item")
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", use_container_width=True)

        if st.button("🔍 Predict"):
            with st.spinner("Analyzing image..."):
                # Preprocess
                img_resized = image.resize((224, 224))
                img_array = img_to_array(img_resized) / 255.0
                img_array = np.expand_dims(img_array, axis=0)

                # Predict
                predictions = model.predict(img_array)[0]
                pred_idx = int(np.argmax(predictions))
                pred_class = idx_to_class[pred_idx]
                confidence = float(predictions[pred_idx]) * 100

            # ---------------- RESULT ----------------
            st.success(f"### Prediction: **{pred_class.upper()}**")
            st.write(f"**Confidence Score:** {confidence:.2f}%")
            st.progress(min(int(confidence), 100))

            st.info(f"♻️ Suggested disposal: {DISPOSAL_TIPS.get(pred_class, 'Check local recycling guidelines')}")

            # Show all class probabilities
            with st.expander("See detailed prediction breakdown"):
                for i, prob in enumerate(predictions):
                    st.write(f"{idx_to_class[i]}: {prob*100:.2f}%")
    else:
        st.info("👆 Please upload an image to get started.")

# ---------------- TAB 2: ABOUT ----------------
with tab2:
    st.subheader("About this Project")
    st.markdown("""
    **Course:** BIT4443 - Deep Learning
    **Project:** AI Application Development (Computer Vision)

    **Problem:**
    Many people are unsure how to correctly sort waste for recycling,
    leading to contaminated recycling streams and more waste ending up in landfills.

    **Solution:**
    This application uses a deep learning model (MobileNetV2, transfer learning)
    to classify an uploaded image of waste into one of 6 categories:
    cardboard, glass, metal, paper, plastic, or trash — and recommends
    the correct disposal bin.

    **Model:** MobileNetV2 (pre-trained on ImageNet, fine-tuned on TrashNet dataset)

    **Team Members:**
    - [ABDALLA ABDELRAHMAN ABBAKER TERAB] - [202501010450]
    - [ALAM ALDIN OMER ADAM ABUZAMIM ] - [20240810006]
    - [MOHAMED DEYAELDIN MUSTAFA  ] - [202505010510]
    """)

st.markdown("---")
st.caption("BIT4443 Deep Learning Group Project · Semester 202605")
