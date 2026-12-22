import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

with open(Path(__file__).parent / "random.pkl", "rb") as f:
    model = pickle.load(f)

# Assumes LabelEncoder (alphabetical order) was used in training.
# Change these lists if your notebook encoded them differently.
OPTIONS = {
    "Gender": ["Female", "Male"],
    "Blood Type": ["A+", "A-", "AB+", "AB-", "B+", "B-", "O+", "O-"],
    "Medical Condition": ["Arthritis", "Asthma", "Cancer", "Diabetes", "Hypertension", "Obesity"],
    "Insurance Provider": ["Aetna", "Blue Cross", "Cigna", "Medicare", "UnitedHealthcare"],
    "Admission Type": ["Elective", "Emergency", "Urgent"],
    "Medication": ["Aspirin", "Ibuprofen", "Lipitor", "Paracetamol", "Penicillin"],
}
LIMITS = {"Age": (18, 85), "Billing Amount": (0, 55000)}


@app.get("/")
def home():
    return render_template("index.html", options=OPTIONS, limits=LIMITS)


@app.post("/predict")
def predict():
    data = request.get_json(silent=True) or {}
    row = {}
    for name in model.feature_names_in_:
        value = data.get(name)
        if name in OPTIONS:
            if value not in OPTIONS[name]:
                return jsonify(error=f"Choose a value for {name}."), 400
            row[name] = OPTIONS[name].index(value)
        else:
            low, high = LIMITS[name]
            try:
                number = float(value)
            except (TypeError, ValueError):
                number = None
            if number is None or not low <= number <= high:
                return jsonify(error=f"{name} must be between {low} and {high}."), 400
            row[name] = number
    probs = model.predict_proba(pd.DataFrame([row]))[0]
    scores = {str(c): round(float(p) * 100, 1) for c, p in zip(model.classes_, probs)}
    return jsonify(prediction=max(scores, key=scores.get), scores=scores)


if __name__ == "__main__":
    app.run(debug=True)
