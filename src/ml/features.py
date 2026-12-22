# src/ml/features.py
"""Features for the medal model: turns the modelling table into six numeric columns.

Everything that is LEARNED (typical heights, category codes) is learned on the TRAIN part only, then applied
unchanged to validation, test and to whatever a user types into the AI tab.

    fb = FeatureBuilder().fit(train)
    X_train, X_val = fb.transform(train), fb.transform(val)
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder

NUMERIC = ["age", "height", "weight"]
CATEGORICAL = ["gender", "discipline", "country_code"]
FEATURES = NUMERIC + CATEGORICAL          # exactly the six things a user can type in the AI tab

# These columns come from the medal result itself. Using one as a feature would hand the model the answer.
LEAKY = {"won_medal", "n_medals", "gold", "silver", "bronze", "best_medal", "label_unclear"}
assert not LEAKY & set(FEATURES), "a medal-derived column slipped into the features"

# Plain-language names, for charts and for the sentence under the prediction
PLAIN_NAMES = {"age": "Age", "height": "Height", "weight": "Weight",
               "gender": "Gender", "discipline": "Sport", "country_code": "Country"}


class FeatureBuilder:
    """fit() learns from the training athletes; transform() turns any athletes into model-ready numbers."""

    def fit(self, train: pd.DataFrame) -> "FeatureBuilder":
        # typical age / height / weight: overall, and per sport (a gymnast and a basketball player differ a lot)
        self.overall_median_ = train[NUMERIC].median()
        self.sport_median_ = train.groupby("discipline")[NUMERIC].median()
        # sport, country and gender become numbers; a value never seen in training becomes "missing" (NaN)
        self.encoder_ = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan)
        self.encoder_.fit(self._categories(train))
        return self

    @staticmethod
    def _categories(df: pd.DataFrame) -> pd.DataFrame:
        return df[CATEGORICAL].astype(object).fillna("Unknown").astype(str)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[FEATURES].copy()
        for col in NUMERIC:
            typical_for_sport = X["discipline"].map(self.sport_median_[col])
            X[col] = X[col].astype(float).fillna(typical_for_sport).fillna(self.overall_median_[col])
        X[CATEGORICAL] = self.encoder_.transform(self._categories(X))
        return X[FEATURES].astype(float)


def inputs_to_frame(inputs: dict) -> pd.DataFrame:
    """One row from what a user typed (keys = FEATURES). A missing key is filled like missing data in training."""
    return pd.DataFrame([{col: inputs.get(col) for col in FEATURES}])