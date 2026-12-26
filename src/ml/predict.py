"""
AI prediction module.
Loads the existing trained XGBoost model and predicts medal likelihood.
"""

import math
from pathlib import Path

import joblib
import pandas as pd


# Project paths
ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "model.joblib"

# Features expected by the trained model
FEATURES = [
    "age",
    "height",
    "gender",
    "discipline",
    "country_code"
]


def load_model():
    """Load the existing trained model artifact."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


def predict_medal(age, height, gender, discipline, country_code):
    """
    Predict whether an athlete is likely to win a medal.

    Returns:
        prediction, probability, threshold
    """

    # 1. Validate inputs
    if age is None:
        raise ValueError("Age is required.")

    age = float(age)

    if not 10 <= age <= 80:
        raise ValueError("Age must be between 10 and 80.")

    if height is not None:
        height = float(height)

        # NaN means "no height": the preprocessor fills it in
        if not math.isnan(height) and not 100 <= height <= 250:
            raise ValueError("Height must be between 100 and 250 cm.")

    if gender not in ["Male", "Female"]:
        raise ValueError("Invalid gender.")

    if not discipline or not country_code:
        raise ValueError("Sport and country are required.")

    # 2. Load model artifact
    artifact = load_model()

    model = artifact["model"]
    preprocessor = artifact["preprocessor"]
    threshold = float(artifact["threshold"])

    # 3. Prepare input data
    input_data = pd.DataFrame([{
        "age": age,
        "height": height,
        "gender": gender,
        "discipline": discipline,
        "country_code": country_code
    }], columns=FEATURES)

    # 4. Apply existing preprocessing
    X = preprocessor.transform(input_data)

    # 5. Predict medal probability
    probabilities = model.predict_proba(X)[0]

    classes = list(model.classes_)
    positive_index = classes.index(1)

    probability = float(probabilities[positive_index])

    # 6. Apply saved threshold
    prediction = int(probability >= threshold)

    return prediction, probability, threshold