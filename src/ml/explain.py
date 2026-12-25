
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
    """
    Explain one athlete prediction using grouped SHAP values.

    All transformed One-Hot columns are grouped into their
    corresponding original feature.

    Returns:
        explanation_df: SHAP contributions for the five original features.
        base_value: Base output of the model for the medal class.
    """

    # 1. Load the existing trained model
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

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

    # 3. Apply the fitted preprocessing
    X = preprocessor.transform(input_data)

    # 4. Retrieve transformed feature names
    transformed_names = preprocessor.get_feature_names_out()

    # 5. Calculate SHAP values
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    # 6. Handle SHAP output formats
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
            f"but {len(transformed_names)} transformed features exist."
        )

    # 7. Group One-Hot columns by their original feature
    grouped_values = {
        feature: 0.0
        for feature in FEATURES
    }

    unmatched_features = []

    for name, value in zip(transformed_names, values):

        # Remove the ColumnTransformer prefix.
        # Examples:
        # numerical__age -> age
        # categorical__country_code_FRA -> country_code_FRA

        transformed_name = str(name).split("__")[-1]

        matched = False

        for feature in FEATURES:

            if (
                transformed_name == feature
                or transformed_name.startswith(feature + "_")
            ):
                grouped_values[feature] += float(value)
                matched = True
                break

        if not matched:
            unmatched_features.append(transformed_name)

    # 8. Check that all transformed columns were recognized
    if unmatched_features:
        raise ValueError(
            "Some transformed features could not be grouped: "
            + ", ".join(unmatched_features)
        )

    # 9. Build the final DataFrame using fixed display names
    explanation_df = pd.DataFrame([
        {
            "Feature": DISPLAY_NAMES[feature],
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

    # 10. Retrieve the base value
    expected_value = np.asarray(explainer.expected_value).reshape(-1)

    if len(expected_value) > 1:
        base_value = expected_value[1]
    else:
        base_value = expected_value[0]

    return explanation_df, float(base_value)
