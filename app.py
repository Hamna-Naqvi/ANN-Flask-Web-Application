
from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
import joblib
import os

app = Flask(__name__)

# Load trained ANN model and scaler
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = tf.keras.models.load_model(os.path.join(BASE_DIR, "model", "model.keras"))
scaler = joblib.load(os.path.join(BASE_DIR, "model", "scaler.pkl"))

# Feature names
features = [
    "Area",
    "MajorAxisLength",
    "MinorAxisLength",
    "Eccentricity",
    "ConvexArea",
    "Extent",
    "Perimeter"
]

@app.route("/")
def home():
    return render_template("index.html", features=features)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get input values
        values = []

        for feature in features:
            value = request.form.get(feature)

            if value is None or value.strip() == "":
                raise ValueError("All fields are required.")

            values.append(float(value))

        # Convert input into array
        input_data = np.array([values])

        # Apply saved scaler
        input_scaled = scaler.transform(input_data)

        # ANN prediction
        prediction = model.predict(input_scaled, verbose=0)

        # LabelEncoder sorted alphabetically during training: Besni = 0, Kecimen = 1
        predicted_class = "Kecimen" if prediction[0][0] >= 0.5 else "Besni"

        return render_template(
            "result.html",
            prediction=predicted_class
        )

    except (ValueError, TypeError):
        return "Error: Please enter valid numerical values in all fields."


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
