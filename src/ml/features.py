
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


# ==========================================
# 1. FEATURES DEFINITION
# ==========================================

# Features used for medal prediction
PREDICTION_FEATURES = [
    "age",
    "height",
    "gender",
    "discipline",
    "country_code"
]

# Features used for athlete clustering
CLUSTERING_FEATURES = [
    "age",
    "height",
    "gender",
    "discipline"
]

# Target variable for medal prediction
TARGET = "won_medal"


# ==========================================
# 2. FEATURE DESCRIPTIONS
# ==========================================

FEATURE_DESCRIPTIONS = {
    "age": "Age of the athlete in years.",
    "height": "Height of the athlete in centimeters.",
    "gender": "Gender of the athlete.",
    "discipline": "Sport discipline in which the athlete competes.",
    "country_code": "Country code representing the athlete's country.",
    "won_medal": "Target variable indicating whether the athlete won a medal."
}


def get_feature_descriptions():
    """
    Return descriptions of the features used for modelling.
    """
    return FEATURE_DESCRIPTIONS.copy()


# ==========================================
# 3. NUMERICAL AND CATEGORICAL FEATURES
# ==========================================

NUMERICAL_FEATURES = [
    "age",
    "height"
]

CATEGORICAL_FEATURES = [
    "gender",
    "discipline",
    "country_code"
]


# ==========================================
# 4. DATA VALIDATION
# ==========================================

def validate_features(athletes: pd.DataFrame, required_features: list):
    """
    Check whether all required columns exist in the dataset.
    """

    missing_columns = [
        col for col in required_features
        if col not in athletes.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )


# ==========================================
# 5. MEDAL PREDICTION DATA PREPARATION
# ==========================================

def prepare_prediction_data(athletes: pd.DataFrame):
    """
    Prepare athlete data for medal prediction.
    Returns X (features) and y (target).
    """

    validate_features(
        athletes,
        PREDICTION_FEATURES + [
            TARGET,
            "is_competitor",
            "label_unclear"
        ]
    )

    data = athletes[
        (athletes["is_competitor"] == True) &
        (athletes["label_unclear"] == False)
    ].copy()

    X = data[PREDICTION_FEATURES].copy()
    y = data[TARGET].copy()

    return X, y


# ==========================================
# 6. ATHLETE CLUSTERING DATA PREPARATION
# ==========================================

def prepare_clustering_data(athletes: pd.DataFrame):
    """
    Prepare athlete data for clustering.
    Returns X without medal information.
    """

    validate_features(
        athletes,
        CLUSTERING_FEATURES + ["is_competitor"]
    )

    data = athletes[
        athletes["is_competitor"] == True
    ].copy()

    X = data[CLUSTERING_FEATURES].copy()

    return X


# ==========================================
# 7. PREPROCESSING PIPELINE
# ==========================================

def create_preprocessor(features):
    """
    Create a preprocessing pipeline:
    - Fill missing numerical values with the median.
    - Scale numerical features.
    - Fill missing categorical values with the most frequent value.
    - Encode categorical features using One-Hot Encoding.
    """

    numerical_features = [
        col for col in features
        if col in NUMERICAL_FEATURES
    ]

    categorical_features = [
        col for col in features
        if col in CATEGORICAL_FEATURES
    ]

    transformers = []

    if numerical_features:
        numerical_pipeline = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])

        transformers.append(
            ("numerical", numerical_pipeline, numerical_features)
        )

    if categorical_features:
        categorical_pipeline = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ])

        transformers.append(
            ("categorical", categorical_pipeline, categorical_features)
        )

    preprocessor = ColumnTransformer(
        transformers=transformers
    )

    return preprocessor


# ==========================================
# 8. SPECIFIC PREPROCESSORS
# ==========================================

def create_prediction_preprocessor():
    """
    Create the preprocessing pipeline for medal prediction.
    """
    return create_preprocessor(PREDICTION_FEATURES)


def create_clustering_preprocessor():
    """
    Create the preprocessing pipeline for athlete clustering.
    """
    return create_preprocessor(CLUSTERING_FEATURES)
