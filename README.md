
# 🌱 Plant Disease Detection Using Deep Learning


<p align="center">
  <img src="https://img.shields.io/badge/Deep%20Learning-8A2BE2?style=for-the-badge&logo=pytorch&logoColor=white"/>
  <img src="https://img.shields.io/badge/Computer%20Vision-0078D4?style=for-the-badge&logo=opencv&logoColor=white"/>
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white"/>
  <img src="https://img.shields.io/badge/EfficientNetB0-0D9488?style=for-the-badge&logo=keras&logoColor=white"/>
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white"/>
</p>


---

## 📌 Project Overview

Plant Disease Detection is a Deep Learning-based project developed to identify plant diseases from leaf images using image classification techniques.

The project uses the PlantVillage dataset and an EfficientNetB0-based Convolutional Neural Network (CNN) architecture to classify plant leaf images into 38 different categories.

The trained model achieved **95.86% validation accuracy**, and a Streamlit application provides an interactive interface for uploading leaf images and obtaining predictions.

---

## 🎯 Project Objectives

- Analyze plant leaf images for disease classification.
- Work with a large agricultural image dataset.
- Perform image preprocessing and preparation.
- Develop a Deep Learning image classification model.
- Apply transfer learning using EfficientNetB0.
- Train and evaluate the model.
- Classify plant leaves into 38 categories.
- Develop an interactive Streamlit application.

---

## 📊 Dataset Information

- **Dataset:** PlantVillage
- **Total Images:** 54,305
- **Number of Classes:** 38
- **Training Images:** 43,444
- **Validation Images:** 10,861
- **Image Input Shape:** 224 × 224 × 3
- **Problem Type:** Multi-Class Image Classification

The dataset contains images of healthy and diseased plant leaves across different categories.

---

## ⚙️ Technical Approach

### 1. Dataset Preparation

Used the PlantVillage dataset containing 54,305 plant leaf images across 38 classes.

### 2. Image Preprocessing

Prepared images with a target input size of 224 × 224 × 3 for the EfficientNetB0 architecture.

### 3. Data Splitting

Organized the dataset into training and validation sets.

- Training: 43,444 images
- Validation: 10,861 images

### 4. Model Development

Implemented EfficientNetB0 for multi-class plant disease image classification.

### 5. Model Training

Trained and fine-tuned the model using TensorFlow and Keras.

### 6. Model Evaluation

Evaluated the trained model using validation accuracy.

### 7. Model Saving

Saved the trained model and supporting class information for application use.

### 8. Application Development

Developed a Streamlit application that allows users to upload plant leaf images and receive predicted disease categories.

---

## 📈 Model Performance & Results

**Model Architecture:** EfficientNetB0

**Framework:** TensorFlow / Keras

**Classification Classes:** 38

**Validation Accuracy:** 95.86%

The fine-tuned EfficientNetB0 model achieved **95.86% validation accuracy** on the validation dataset.

This demonstrates the model's ability to classify plant leaf images across the 38 supported categories.

---

## 🛠️ Technologies & Tools

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras |
| Model Architecture | EfficientNetB0 |
| Image Processing | Image Classification |
| Data Analysis | NumPy, Pandas |
| Application | Streamlit |
| Development | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |

---

## 📂 Project Structure

```text
plant-disease-detection/
│
├── models/
│   └── plant_disease_v2/
│       ├── best_model_finetuned.keras
│       ├── class_names.json
│       └── ...
│
├── app/
│   └── ...
│
├── requirements.txt
├── README.md
└── ...
```

*Note: Adjust the folder and file names above according to your actual repository structure.*

---

## 💡 Key Skills Demonstrated

- Exploratory Data Understanding
- Image Data Preprocessing
- Deep Learning
- Convolutional Neural Networks
- Transfer Learning
- EfficientNetB0
- TensorFlow and Keras
- Multi-Class Classification
- Model Training and Evaluation
- Model Saving and Loading
- Streamlit Application Development
- Git and GitHub

---

## 🌍 Potential Real-World Applications

- Plant disease image classification
- Agricultural disease identification support
- Crop health monitoring research
- Agricultural image analysis
- AI-based agricultural research applications

*This project is an educational classification system. Its predictions should not be treated as a definitive agricultural diagnosis.*

---

## 🚀 Future Improvements

- Expand the dataset with additional plant images.
- Improve model generalization across different image conditions.
- Experiment with additional Deep Learning architectures.
- Enhance the Streamlit user interface.
- Explore mobile-friendly deployment.
- Evaluate model performance on external images.

---

## 👨‍💻 Author

<div align="center">

### Vinayak Kumar

**JUNIOR DATA SCIENTIST**

<a href="https://github.com/kumarvinayak10012004-glitch">GitHub</a>
&nbsp; · &nbsp;
<a href="https://www.linkedin.com/in/vinayak-kumar-561757377/">LinkedIn</a>
&nbsp; · &nbsp;
<a href="https://kumarvinayak10012004-glitch.github.io/vinayak-portfolio/">Portfolio</a>
&nbsp; · &nbsp;
<a href="mailto:kumarvinayak10012004@gmail.com">Email</a>

</div>

---

<p align="center">
  <b>LEARN • EXPERIMENT • BUILD • IMPROVE</b>
  <br/>
  ⭐ If you find this project useful, consider giving it a star!
</p>
