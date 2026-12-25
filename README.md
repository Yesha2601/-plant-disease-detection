# 🌱 AI-Based Plant Disease Detection System

An AI-powered web application that detects plant leaf diseases using Deep Learning and Computer Vision. Users can upload a leaf image, receive a disease prediction, view confidence scores, explore disease information, and download a PDF report.

## 🚀 Features

- Plant disease classification using a trained deep learning model.
- Image upload and preprocessing.
- Prediction with confidence percentage.
- Disease symptoms and prevention information.
- Grad-CAM visualization for model explainability.
- Prediction history.
- Downloadable PDF disease reports.
- Interactive Streamlit web interface.

## 🛠️ Technologies Used

- Python
- TensorFlow / Keras
- MobileNetV2
- OpenCV
- NumPy
- Streamlit
- Grad-CAM
- ReportLab

## 📂 Project Structure

```text
plant-disease-detection/
├── app.py
├── train_model.py
├── gradcam_utils.py
├── models/
│   ├── plant_disease_model.h5
│   └── class_indices.json
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Run Locally

1. Clone the repository:

```bash
git clone https://github.com/Yesha2601/-plant-disease-detection.git
```

2. Open the project folder:

```bash
cd -plant-disease-detection
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the application:

```bash
streamlit run app.py
```

## 🧠 Model

The project uses a trained MobileNetV2-based deep learning model to classify plant leaf images into 15 disease and healthy categories across pepper, potato, and tomato plants.

## 🌐 Deployment

Deployed using Streamlit Community Cloud.

## 🎯 Project Objective

To demonstrate how Artificial Intelligence, Deep Learning, and Computer Vision can support early plant disease identification and provide accessible disease information.

## ⚠️ Disclaimer

This application is an educational AI project. Predictions should not replace professional agricultural diagnosis.

## 👩‍💻 Author

**Yesha Parikh**

GitHub: https://github.com/Yesha2601

LinkedIn: https://www.linkedin.com/in/yesha-parikh-500865320/
