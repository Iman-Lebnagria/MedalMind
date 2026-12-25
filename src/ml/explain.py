
"""
SHAP explanation module.
Explains individual XGBoost medal predictions.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap


ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "model.joblib"

FEATURES = [
    "age",
    "height",
    "gender",
    "discipline",
    "country_code"
]


def explain_medal(age, height, gender, discipline, country_code):
    """
    Explain one athlete prediction using SHAP.

    Returns:
        explanation_df: grouped SHAP values for the five original features
        base_value: model's base output
    """

    # 1. Load the existing model and fitted preprocessor
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    artifact = joblib.load(MODEL_PATH)

    model = artifact["model"]
    preprocessor = artifact["preprocessor"]

    # 2. Prepare the athlete input
    input_data = pd.DataFrame([{
        "age": float(age),
        "height": float(height) if height is not None else np.nan,
        "gender": gender,
        "discipline": discipline,
        "country_code": country_code
    }], columns=FEATURES)

    # 3. Apply the exact preprocessing used during training
    X = preprocessor.transform(input_data)

    # 4. Get names of transformed features
    transformed_names = preprocessor.get_feature_names_out()

    # 5. Calculate SHAP values
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    # 6. Handle different SHAP output formats
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    shap_values = np.asarray(shap_values)

    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

    values = shap_values.reshape(-1)

    if len(values) != len(transformed_names):
        raise ValueError(
            "SHAP values and transformed feature names do not match."
        )

    # 7. Group transformed features into original features
    grouped_values = {}

    for feature in FEATURES:
        contributions = []

        for name, value in zip(transformed_names, values):
            name = str(name)

            original_name = name.split("__")[-1]

            if (
                original_name == feature
                or original_name.startswith(feature + "_")
            ):
                contributions.append(float(value))

        grouped_values[feature] = sum(contributions)

    # 8. Build a readable explanation
    descriptions = {
        "age": "Age",
        "height": "Height",
        "gender": "Gender",
        "discipline": "Sport",
        "country_code": "Country"
    }

    explanation_df = pd.DataFrame([
        {
            "Feature": descriptions[feature],
            "SHAP value": grouped_values[feature]
        }
        for feature in FEATURES
    ])

    explanation_df["Impact"] = np.where(
        explanation_df["SHAP value"] >= 0,
        "Positive",
        "Negative"
    )

    explanation_df["Absolute impact"] = (
        explanation_df["SHAP value"].abs()
    )

    explanation_df = explanation_df.sort_values(
        "Absolute impact",
        ascending=False
    ).reset_index(drop=True)

    # 9. Return the explanation and base value
    base_value = np.asarray(explainer.expected_value).reshape(-1)[0]

    return explanation_df, float(base_value)
