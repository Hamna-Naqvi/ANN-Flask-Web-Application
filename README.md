# Raisin Classification System

A Flask web app that classifies raisins as **Besni** or **Kecimen** using an Artificial Neural Network (ANN) built with TensorFlow/Keras.

## Dataset
[Raisin Dataset](https://archive.ics.uci.edu/dataset/850/raisin) (900 samples, 450 per class). Seven morphological features are used: `Area`, `MajorAxisLength`, `MinorAxisLength`, `Eccentricity`, `ConvexArea`, `Extent`, `Perimeter`.

## Model
Architecture: `Input(7) → Dense(16) → Dense(8) → Dense(1, sigmoid)`, trained with early stopping. The notebook also compares 18 configurations (3 activations × 2 losses × 3 optimizers).

## Project Structure
```
├── app.py               # Flask application
├── templates/           # index.html, result.html
├── static/              # style.css
├── model/               # model.keras, scaler.pkl
├── data/                # Raisin_Dataset.xlsx
├── notebooks/ANN.ipynb  # training & experiments
├── Dockerfile
└── requirements.txt
```

## Run Locally
```bash
git clone https://github.com/<your-username>/raisin-classification.git
cd raisin-classification
pip install -r requirements.txt
python app.py
```
Open http://127.0.0.1:5000

## Run with Docker
```bash
docker build -t raisin-classifier .
docker run -p 5000:5000 raisin-classifier
```

## How to Use
1. Open the website.
2. Enter all seven raisin features.
3. Click **Predict Raisin Class**.
4. View the predicted class.

## Tech Stack
Python · TensorFlow/Keras · Flask · scikit-learn · HTML/CSS
