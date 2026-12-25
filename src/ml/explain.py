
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

DISPLAY_NAMES = {
    "age": "Age",
    "height": "Height",
    "gender": "Gender",
    "discipline": "Sport",
    "country_code": "Country"
}


def explain_medal(age, height, gender, discipline, country_code):
    """Explain one athlete prediction with grouped SHAP values."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    artifact = joblib.load(MODEL_PATH)
    model = artifact["model"]
    preprocessor = artifact["preprocessor"]

    input_data = pd.DataFrame([{
        "age": float(age),
        "height": float(height) if height is not None else np.nan,
        "gender": gender,
        "discipline": discipline,
        "country_code": country_code
    }], columns=FEATURES)

    X = preprocessor.transform(input_data)
    transformed_names = preprocessor.get_feature_names_out()

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    shap_values = np.asarray(shap_values)

    if shap_values.ndim == 3:
        shap_values = shap_values[0, :, 1]
    elif shap_values.ndim == 2:
        shap_values = shap_values[0]

    values = np.asarray(shap_values).reshape(-1)

    if len(values) != len(transformed_names):
        raise ValueError(
            f"SHAP returned {len(values)} values, "
            f"but {len(transformed_names)} features were transformed."
        )

    grouped_values = {feature: 0.0 for feature in FEATURES}

    for name, value in zip(transformed_names, values):
        transformed_name = str(name).split("__")[-1]

        for feature in FEATURES:
            if (
                transformed_name == feature
                or transformed_name.startswith(feature + "_")
            ):
                grouped_values[feature] += float(value)
                break

    explanation_df = pd.DataFrame([
        {
            "Feature": DISPLAY_NAMES[feature],
            "SHAP value": grouped_values[feature],
            "Impact": (
                "Positive" if grouped_values[feature] >= 0
                else "Negative"
            )
        }
        for feature in FEATURES
    ])

    explanation_df["Absolute impact"] = (
        explanation_df["SHAP value"].abs()
    )

    explanation_df = explanation_df.sort_values(
        "Absolute impact",
        ascending=False
    ).reset_index(drop=True)

    base_value = np.asarray(explainer.expected_value).reshape(-1)[0]

    return explanation_df, float(base_value)
