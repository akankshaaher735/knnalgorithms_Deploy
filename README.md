# Violet Pulse — Educational heart disease classification using KNN.

An educational machine learning web application that uses a trained **K-Nearest Neighbors (KNN)** classifier to demonstrate binary heart-disease classification from 11 input features.

## Application Preview

![Live application interface](assets/application-preview.jpg)

## 🚀 Live Demo
[https://knnalgorithms-deploy-d289.onrender.com](https://knnalgorithms-deploy-d289.onrender.com/)

## ✨ Features
- 11 health-related input features.
- KNN-based prediction.
- Displays the model prediction and an estimated count of positive neighbor votes. Individual matching patient records are not displayed.
- Interactive web interface.

## Model workflow

The Flask backend validates inputs, constructs a row in the model's original feature order, and obtains a classification using the saved KNN model. The app derives the displayed vote count from the model's class probability and configured number of neighbors.

## Evaluation and limitations

The training dataset source, train/test split and held-out performance metrics are not documented in this README. These should be recorded before relying on model performance. Neighbor votes are not a clinically validated risk probability. Use synthetic example inputs and do not use this project to make healthcare decisions.

## 🛠️ Technologies
- Python
- Machine Learning (KNN)
- Flask
- Scikit-learn
- HTML & CSS
- Render

## 📂 Project Files
- `app.py` – Flask application
- `knnmodel.pkl` – Trained ML model
- `requirements.txt` – Required libraries

## ⚙️ Run Locally

```bash
git clone https://github.com/akankshaaher735/knnalgorithms_Deploy.git
cd knnalgorithms_Deploy
pip install -r requirements.txt
python app.py
```

Open: `http://127.0.0.1:5000/`

## 👩‍💻 Author
**Akanksha Aher**

Python | Machine Learning | Data Science

*Note: This project is for educational purposes only and is not intended for medical diagnosis.*
