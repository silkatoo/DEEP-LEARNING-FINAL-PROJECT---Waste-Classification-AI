# Waste Classification AI

## Project Overview

Waste Classification AI is an image classification application that uses deep learning to classify waste images into six categories:

- Cardboard
- Glass
- Metal
- Paper
- Plastic
- Trash

The trained model is integrated into a Streamlit web application where users can upload a waste image and receive a predicted waste category with a confidence score.

## Technologies Used

- Python
- TensorFlow / Keras
- MobileNetV2
- Streamlit
- NumPy
- Pillow

## Model

The project uses a MobileNetV2-based deep learning model trained for six-class waste classification.

### Classes

1. Cardboard
2. Glass
3. Metal
4. Paper
5. Plastic
6. Trash

## Model Performance

The model achieved:

- Validation Accuracy: **71%**
- Macro Precision: **0.72**
- Macro Recall: **0.64**
- Macro F1-score: **0.66**
- Weighted Precision: **0.73**
- Weighted Recall: **0.71**
- Weighted F1-score: **0.70**

The strongest recall was achieved for the Paper class (0.92), while Trash was the most challenging class with a recall of 0.26.

## Project Structure

```text
Waste-Classification-AI/
│
├── app.py
├── requirements.txt
├── class_indices.json
├── waste_classifier_model.h5
├── README.md
└── .gitignore