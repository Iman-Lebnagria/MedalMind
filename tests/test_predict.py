
"""Unit tests for the medal prediction module."""

import pytest

from src.ml import predict as predict_module


class FakePreprocessor:
    """Minimal preprocessor for isolated prediction tests."""

    def transform(self, data):
        return data


class FakeModel:
    """Minimal binary classifier."""

    classes_ = [0, 1]

    def predict_proba(self, X):
        return [[0.70, 0.30]]


@pytest.fixture
def fake_artifact(monkeypatch):
    """Replace the real model with a controlled test model."""

    artifact = {
        "model": FakeModel(),
        "preprocessor": FakePreprocessor(),
        "threshold": 0.25
    }

    monkeypatch.setattr(
        predict_module,
        "load_model",
        lambda: artifact
    )


def test_predict_medal_returns_expected_values(fake_artifact):
    prediction, probability, threshold = (
        predict_module.predict_medal(
            age=26,
            height=178,
            gender="Female",
            discipline="3x3 Basketball",
            country_code="AFG"
        )
    )

    assert prediction == 1
    assert probability == pytest.approx(0.30)
    assert threshold == pytest.approx(0.25)


def test_prediction_below_threshold_is_negative(monkeypatch):
    artifact = {
        "model": type(
            "FakeModel",
            (),
            {
                "classes_": [0, 1],
                "predict_proba": lambda self, X: [[0.90, 0.10]]
            }
        )(),
        "preprocessor": FakePreprocessor(),
        "threshold": 0.25
    }

    monkeypatch.setattr(
        predict_module,
        "load_model",
        lambda: artifact
    )

    prediction, probability, threshold = (
        predict_module.predict_medal(
            26, 178, "Female", "3x3 Basketball", "AFG"
        )
    )

    assert prediction == 0
    assert probability == pytest.approx(0.10)


def test_age_is_required():
    with pytest.raises(ValueError, match="Age is required"):
        predict_module.predict_medal(
            None, 178, "Female", "3x3 Basketball", "AFG"
        )


@pytest.mark.parametrize("age", [9, 81])
def test_age_must_be_in_valid_range(age):
    with pytest.raises(ValueError, match="Age must be between 10 and 80"):
        predict_module.predict_medal(
            age, 178, "Female", "3x3 Basketball", "AFG"
        )


@pytest.mark.parametrize("height", [99, 231])
def test_height_must_be_in_valid_range(height):
    with pytest.raises(ValueError, match="Height must be between 100 and 230"):
        predict_module.predict_medal(
            26, height, "Female", "3x3 Basketball", "AFG"
        )


def test_height_can_be_missing(fake_artifact):
    prediction, probability, threshold = (
        predict_module.predict_medal(
            26, None, "Female", "3x3 Basketball", "AFG"
        )
    )

    assert prediction == 1
    assert probability == pytest.approx(0.30)


def test_invalid_gender_is_rejected():
    with pytest.raises(ValueError, match="Invalid gender"):
        predict_module.predict_medal(
            26, 178, "Other", "3x3 Basketball", "AFG"
        )


@pytest.mark.parametrize(
    "discipline,country_code",
    [
        (None, "AFG"),
        ("3x3 Basketball", None)
    ]
)
def test_sport_and_country_are_required(discipline, country_code):
    with pytest.raises(ValueError, match="Sport and country are required"):
        predict_module.predict_medal(
            26, 178, "Female", discipline, country_code
        )
