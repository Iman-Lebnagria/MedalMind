# tests/test_validation.py
import pandas as pd
import pytest

from src.ml.validation import build_limits, validate_inputs


@pytest.fixture
def limits():
    df = pd.DataFrame({"age": [12.0, 65.0], "height": [140.0, 222.0], "gender": ["Male", "Female"],
                       "discipline": ["Judo", "Rowing"], "country_code": ["FRA", "USA"]})
    return build_limits(df)


def test_valid_input(limits):
    r = validate_inputs(24, "Female", "Judo", "FRA", 170, limits)
    assert r.ok and not r.errors and not r.warnings
    assert r.values["age"] == 24 and r.values["discipline"] == "Judo"


def test_height_is_optional(limits):
    r = validate_inputs(24, "Male", "Rowing", "USA", None, limits)
    assert r.ok and pd.isna(r.values["height"])
    assert validate_inputs(24, "Male", "Rowing", "USA", "", limits).ok


def test_missing_age(limits):
    r = validate_inputs(None, "Male", "Judo", "FRA", None, limits)
    assert not r.ok and "age" in r.errors[0].lower()


def test_impossible_age_and_height(limits):
    assert not validate_inputs(5, "Male", "Judo", "FRA", None, limits).ok
    assert not validate_inputs(200, "Male", "Judo", "FRA", None, limits).ok
    assert not validate_inputs(24, "Male", "Judo", "FRA", 20, limits).ok


def test_text_instead_of_number(limits):
    r = validate_inputs("abc", "Male", "Judo", "FRA", "tall", limits)
    assert not r.ok and len(r.errors) == 2


def test_unknown_sport_country_gender(limits):
    r = validate_inputs(24, "Other", "Chess", "XXX", None, limits)
    assert not r.ok and len(r.errors) == 3


def test_unusual_but_possible_gives_warning_not_error(limits):
    r = validate_inputs(70, "Male", "Judo", "FRA", 230, limits)
    assert r.ok and len(r.warnings) == 2


def test_all_errors_reported_together(limits):
    r = validate_inputs(None, "x", "y", "z", "q", limits)
    assert len(r.errors) == 5