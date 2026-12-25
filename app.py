
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import cv2
import hashlib

from PIL import Image
from io import BytesIO
from datetime import datetime

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.utils import simpleSplit

from gradcam_utils import make_gradcam_heatmap, overlay_gradcam


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="wide"
)


# --------------------------------------------------
# 2. SESSION STATE
# --------------------------------------------------

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if "processed_images" not in st.session_state:
    st.session_state.processed_images = set()


# --------------------------------------------------
# 3. LOAD TRAINED MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "models/plant_disease_model.h5"
    )


model = load_model()


# --------------------------------------------------
# 4. LOAD CLASS LABELS
# --------------------------------------------------

with open("models/class_indices.json", "r") as file:
    class_indices = json.load(file)

class_names = {
    int(value): key
    for key, value in class_indices.items()
}


# --------------------------------------------------
# 5. DISEASE INFORMATION
# --------------------------------------------------

disease_info = {

    "Tomato_Septoria_leaf_spot": {
        "symptoms": "Small circular spots with dark borders and grey centres on leaves.",
        "prevention": "Remove infected leaves, avoid overhead watering, and maintain good airflow."
    },

    "Tomato_Spider_mites_Two_spotted_spider_mite": {
        "symptoms": "Tiny yellow or white spots on leaves, sometimes with fine webbing.",
        "prevention": "Monitor plants regularly, remove heavily affected leaves, and manage mite populations."
    },

    "Tomato__Target_Spot": {
        "symptoms": "Brown circular leaf spots that may have concentric rings.",
        "prevention": "Remove infected leaves, improve air circulation, and avoid wet foliage."
    },

    "Tomato__Tomato_mosaic_virus": {
        "symptoms": "Mottled light and dark green leaves, sometimes with distorted growth.",
        "prevention": "Remove infected plants, disinfect tools, and use disease-free seeds."
    },

    "Tomato__Tomato_YellowLeaf__Curl_Virus": {
        "symptoms": "Yellowing, upward curling leaves and stunted plant growth.",
        "prevention": "Control whiteflies, remove infected plants, and use resistant varieties."
    },

    "Tomato_Bacterial_spot": {
        "symptoms": "Small dark spots on leaves, sometimes surrounded by yellow areas.",
        "prevention": "Use healthy seeds, avoid overhead watering, and remove infected plant material."
    },

    "Tomato_Early_blight": {
        "symptoms": "Brown spots with concentric rings, usually on older leaves.",
        "prevention": "Remove infected foliage, rotate crops, and avoid wetting leaves."
    },

    "Tomato_healthy": {
        "symptoms": "No visible disease symptoms detected.",
        "prevention": "Maintain regular watering, good airflow, and balanced plant nutrition."
    },

    "Tomato_Late_blight": {
        "symptoms": "Dark, water-soaked patches that can spread rapidly across leaves.",
        "prevention": "Remove infected plant material and avoid prolonged leaf wetness."
    },

    "Tomato_Leaf_Mold": {
        "symptoms": "Yellow patches on upper leaf surfaces and mould growth underneath.",
        "prevention": "Improve ventilation, reduce humidity, and avoid overhead irrigation."
    },

    "Pepper__bell___Bacterial_spot": {
        "symptoms": "Small dark lesions on leaves and sometimes spots on fruits.",
        "prevention": "Use disease-free seeds, avoid overhead watering, and remove infected foliage."
    },

    "Pepper__bell___healthy": {
        "symptoms": "No visible disease symptoms detected.",
        "prevention": "Maintain proper watering, sunlight, and balanced nutrition."
    },

    "Potato___Early_blight": {
        "symptoms": "Dark leaf spots, often with concentric rings.",
        "prevention": "Remove infected foliage and practise crop rotation."
    },

    "Potato___healthy": {
        "symptoms": "No visible disease symptoms detected.",
        "prevention": "Maintain healthy soil, proper irrigation, and crop rotation."
    },

    "Potato___Late_blight": {
        "symptoms": "Dark, water-soaked patches on leaves that may spread quickly.",
        "prevention": "Remove infected plant material and avoid prolonged leaf wetness."
    }
}


# --------------------------------------------------
# 6. PDF REPORT GENERATOR
# --------------------------------------------------

def generate_pdf_report(
    disease_name,
    confidence,
    symptoms,
    prevention
):

    buffer = BytesIO()

    pdf = canvas.Canvas(
        buffer,
        pagesize=A4
    )

    width, height = A4

    pdf.setTitle("Plant Disease Detection Report")

    pdf.setFont("Helvetica-Bold", 20)

    pdf.drawString(
        50,
        height - 60,
        "Plant Disease Detection Report"
    )

    pdf.setFont("Helvetica", 11)

    pdf.drawString(
        50,
        height - 100,
        f"Generated: {datetime.now().strftime('%d-%m-%Y %H:%M')}"
    )

    pdf.setFont("Helvetica-Bold", 14)

    pdf.drawString(
        50,
        height - 145,
        "Prediction Results"
    )

    pdf.setFont("Helvetica", 11)

    pdf.drawString(
        50,
        height - 175,
        f"Disease: {disease_name}"
    )

    pdf.drawString(
        50,
        height - 200,
        f"Confidence: {confidence * 100:.2f}%"
    )

    pdf.setFont("Helvetica-Bold", 14)

    pdf.drawString(
        50,
        height - 250,
        "Symptoms"
    )

    pdf.setFont("Helvetica", 11)

    y = height - 275

    for line in simpleSplit(symptoms, "Helvetica", 11, width - 100):
        pdf.drawString(50, y, line)
        y -= 18

    y -= 25

    pdf.setFont("Helvetica-Bold", 14)

    pdf.drawString(
        50,
        y,
        "Prevention and Care"
    )

    y -= 25

    pdf.setFont("Helvetica", 11)

    for line in simpleSplit(prevention, "Helvetica", 11, width - 100):
        if y < 60:
            pdf.showPage()
            y = height - 60
            pdf.setFont("Helvetica", 11)

        pdf.drawString(50, y, line)
        y -= 18

    pdf.save()

    buffer.seek(0)

    return buffer


# --------------------------------------------------
# 7. MAIN APPLICATION INTERFACE
# --------------------------------------------------

st.title("🌿 Plant Disease Detection System")

st.write(
    "Upload a plant leaf image to identify its possible "
    "disease using Deep Learning."
)

st.markdown("---")


# --------------------------------------------------
# 8. IMAGE UPLOAD
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "📤 Upload a Plant Leaf Image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    image_array = np.array(image)

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("🌱 Uploaded Leaf Image")

        st.image(
            image,
            use_container_width=True
        )


    # --------------------------------------------------
    # 9. IMAGE PREPROCESSING
    # --------------------------------------------------

    resized_image = image.resize((224, 224))

    img_array = np.array(
        resized_image,
        dtype=np.float32
    ) / 255.0

    img_array = np.expand_dims(
        img_array,
        axis=0
    )


    # --------------------------------------------------
    # 10. DISEASE PREDICTION
    # --------------------------------------------------

    with st.spinner("Analyzing plant leaf..."):

        predictions = model.predict(
            img_array,
            verbose=0
        )

        predicted_class = int(
            np.argmax(predictions[0])
        )

        confidence = float(
            np.max(predictions[0])
        )

        disease_name = class_names[predicted_class]


    # --------------------------------------------------
    # 11. PREDICTION HISTORY RECORDING
    # --------------------------------------------------

    image_hash = hashlib.md5(
        uploaded_file.getvalue()
    ).hexdigest()

    if image_hash not in st.session_state.processed_images:

        st.session_state.prediction_history.append({

            "Image": uploaded_file.name,

            "Disease": disease_name,

            "Confidence": f"{confidence * 100:.2f}%"

        })

        st.session_state.processed_images.add(image_hash)


    # --------------------------------------------------
    # 12. DISPLAY PREDICTION
    # --------------------------------------------------

    with col2:

        st.subheader("🔬 Prediction Result")

        st.success(
            f"Predicted Disease: {disease_name}"
        )

        st.metric(
            label="Prediction Confidence",
            value=f"{confidence * 100:.2f}%"
        )

        st.progress(confidence)


    # --------------------------------------------------
    # 13. DISEASE INFORMATION
    # --------------------------------------------------

    info = disease_info.get(
        disease_name,
        {
            "symptoms": "The model detected this disease category.",

            "prevention": "Inspect the plant regularly, remove severely affected leaves, and maintain good growing conditions."
        }
    )

    st.markdown("---")

    st.subheader("🔍 Disease Information")

    st.write("**Disease Name:**", disease_name)

    st.write("**Symptoms:**", info["symptoms"])

    st.write("**Prevention and Care:**", info["prevention"])


    # --------------------------------------------------
    # 14. DOWNLOAD PDF REPORT
    # --------------------------------------------------

    pdf_report = generate_pdf_report(
        disease_name,
        confidence,
        info["symptoms"],
        info["prevention"]
    )

    st.download_button(

        label="📄 Download Disease Report (PDF)",

        data=pdf_report,

        file_name="plant_disease_report.pdf",

        mime="application/pdf"

    )


    # --------------------------------------------------
    # 15. GRAD-CAM EXPLAINABILITY
    # --------------------------------------------------

    st.markdown("---")

    st.subheader("🧠 Grad-CAM Explainability")

    st.write(
        "The heatmap highlights image regions that influenced "
        "the model's prediction."
    )

    try:

        heatmap = make_gradcam_heatmap(
            img_array,
            model
        )

        original_cv = cv2.cvtColor(
            image_array,
            cv2.COLOR_RGB2BGR
        )

        overlay = overlay_gradcam(
            original_cv,
            heatmap
        )

        overlay = cv2.cvtColor(
            overlay,
            cv2.COLOR_BGR2RGB
        )

        grad_col1, grad_col2 = st.columns(2)

        with grad_col1:

            st.image(
                image,
                caption="Original Leaf Image",
                use_container_width=True
            )

        with grad_col2:

            st.image(
                overlay,
                caption="Grad-CAM Heatmap",
                use_container_width=True
            )

    except Exception as e:

        st.warning(
            f"Grad-CAM visualization unavailable: {e}"
        )


    # --------------------------------------------------
    # 16. DISCLAIMER
    # --------------------------------------------------

    st.markdown("---")

    st.info(
        "This is an AI-generated prediction, not a confirmed "
        "plant diagnosis. Consult an agricultural expert "
        "before taking treatment decisions."
    )


else:

    st.info(
        "Please upload a plant leaf image to start disease detection."
    )


# --------------------------------------------------
# 17. PREDICTION HISTORY
# --------------------------------------------------

st.markdown("---")

st.header("📋 Prediction History")

if st.session_state.prediction_history:

    st.dataframe(
        st.session_state.prediction_history,
        use_container_width=True
    )

    if st.button("🗑️ Clear Prediction History"):

        st.session_state.prediction_history = []

        st.session_state.processed_images = set()

        st.rerun()

else:

    st.info(
        "No prediction history available yet."
    )


# --------------------------------------------------
# 18. FOOTER
# --------------------------------------------------

st.markdown("---")

st.caption(
    "Plant Disease Detection System | "
    "Powered by TensorFlow, MobileNetV2 and Streamlit"
)
