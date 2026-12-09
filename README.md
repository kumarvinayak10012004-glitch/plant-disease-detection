
# 🌿 Plant Disease Detection Using Deep Learning

<div align="center">

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Deep Learning](https://img.shields.io/badge/Deep_Learning-7B2FFF?style=for-the-badge)

**An image-based plant disease classification system powered by EfficientNetB0 and Deep Learning.**

</div>

---

## 📌 Project Overview

Plant diseases can significantly affect agricultural productivity and crop quality. Early identification of plant diseases can help farmers and agricultural professionals make better decisions.

This project develops a Deep Learning-based image classification system that identifies plant diseases from leaf images using the **EfficientNetB0** architecture.

The model is trained on the PlantVillage dataset containing 38 plant disease and healthy leaf categories.

The project also includes a Streamlit web application that allows users to upload leaf images and obtain model predictions.

## 🎯 Project Objectives

- Develop an automated plant disease classification system.
- Apply Transfer Learning using EfficientNetB0.
- Classify plant leaf images into 38 categories.
- Evaluate model performance using validation accuracy.
- Build an interactive application using Streamlit.
- Explore practical applications of Deep Learning in agriculture.

---

## 📂 Dataset Information

**Dataset:** PlantVillage

| Dataset Details | Information |
|---|---:|
| Total Images | 54,305 |
| Number of Classes | 38 |
| Training Images | 43,444 |
| Validation Images | 10,861 |
| Image Size | 224 × 224 |
| Image Channels | 3 (RGB) |

The dataset contains images of healthy and diseased leaves from different plant species.

---

## ⚙️ Technical Approach

### 1. Data Preparation

- Loaded and organised the PlantVillage dataset.
- Resized images to 224 × 224 pixels.
- Prepared RGB image inputs.
- Applied image preprocessing and augmentation.

### 2. Model Development

**Architecture: EfficientNetB0**

- Used Transfer Learning.
- Adapted the pretrained architecture for 38 output classes.
- Fine-tuned the model to improve classification performance.
- Saved the trained model for application inference.

### 3. Model Evaluation

Evaluated the model using validation data.

Key evaluation areas:

- Validation Accuracy
- Classification Performance
- Model Predictions
- Class-wise Disease Recognition

### 4. Application Development

Developed an interactive Streamlit application.

Main functionality:

- Upload plant leaf images.
- Process images for model inference.
- Predict the corresponding plant disease category.
- Display prediction results.

---

## 📊 Model Performance

<div align="center">

<img src="https://img.shields.io/badge/VALIDATION_ACCURACY-95.86%25-00C853?style=for-the-badge"/>

<br/><br/>

| Metric | Result |
|---|---|
| Model Architecture | EfficientNetB0 |
| Classification Classes | 38 |
| Training Samples | 43,444 |
| Validation Samples | 10,861 |
| Validation Accuracy | **95.86%** |
| Input Resolution | 224 × 224 × 3 |

</div>

**Key Achievement:** Achieved 95.86% validation accuracy using an EfficientNetB0-based Deep Learning model across 38 plant disease categories.

---

## 🛠️ Technologies & Tools

| Category | Technologies |
|---|---|
| Programming | Python |
| Deep Learning | TensorFlow, Keras |
| Architecture | EfficientNetB0 |
| Data Processing | NumPy |
| Image Processing | Image preprocessing and augmentation |
| Web Application | Streamlit |
| Development | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |

---

## 📁 Project Structure

```text
plant-disease-detection/
│
├── models/
│   └── plant_disease_v2/
│       ├── best_model_finetuned.keras
│       ├── class_names.json
│       └── model weights
│
├── README.md
│
└── Application and training files
```

*Note: The model directory shown above represents the saved model artifacts. The complete repository may contain additional files and folders.*

---

## 🚀 Key Skills Demonstrated

- Deep Learning
- Computer Vision
- Transfer Learning
- EfficientNetB0
- Image Classification
- Image Preprocessing
- Data Augmentation
- Model Training and Evaluation
- TensorFlow and Keras
- Streamlit Application Development

---

## 🌱 Real-World Applications

- Agricultural image classification.
- Preliminary plant disease identification.
- AI-based agricultural research.
- Smart farming applications.
- Educational demonstrations of Computer Vision.

**Note:** Model predictions are intended for informational and educational purposes and should not replace professional agricultural diagnosis.

---

## 🔮 Future Improvements

- Improve class-wise model evaluation.
- Explore additional model architectures.
- Enhance prediction visualisation.
- Improve application usability.
- Investigate explainable AI techniques.

---

## 👨‍💻 Author

**Vinayak Kumar**

Aspiring Junior Data Scientist | Machine Learning | Deep Learning

- GitHub: [kumarvinayak10012004-glitch](https://github.com/kumarvinayak10012004-glitch)
- LinkedIn: [Vinayak Kumar](https://www.linkedin.com/in/vinayak-kumar-561757377/)
- Portfolio: [Visit Portfolio](https://kumarvinayak10012004-glitch.github.io/vinayak-portfolio/)

---

<div align="center">

### ⭐ If you find this project interesting, consider giving it a star!

**LEARN • EXPERIMENT • BUILD • IMPROVE**

</div>
