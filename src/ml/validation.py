# src/ml/validation.py
"""Checks what a user types into the AI tab BEFORE it reaches the model.

    limits = build_limits(training_table)                 # once, at app start
    result = validate_inputs(age, gender, sport, country, height, limits)
    if not result.ok: show result.errors        # clear messages, no prediction
    else: predict(result.values); show result.warnings next to the answer

Errors = impossible or unknown input (no prediction). Warnings = possible but unlike the training data
(prediction is made, with a caution).
"""
import math
from dataclasses import dataclass, field

HARD_AGE = (10, 80)         # outside this is not a realistic athlete
HARD_HEIGHT = (100, 250)    # cm


@dataclass
class Limits:
    age: tuple
    height: tuple
    genders: list
    sports: list
    countries: list
    sports_with_height: list    # sports where the training data has at least one real height


@dataclass
class Result:
    ok: bool
    values: dict = field(default_factory=dict)
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)


def build_limits(df) -> Limits:
    """Ranges and allowed values taken from the training data (columns age, height, gender, discipline, country_code)."""
    return Limits(
        age=(float(df["age"].min()), float(df["age"].max())),
        height=(float(df["height"].min()), float(df["height"].max())),
        genders=sorted(df["gender"].dropna().unique()),
        sports=sorted(df["discipline"].dropna().unique()),
        countries=sorted(df["country_code"].dropna().unique()),
        sports_with_height=sorted(df.loc[df["height"].notna(), "discipline"].dropna().unique()))


def _to_number(value):
    """None / empty -> None. Text or NaN -> raises ValueError."""
    if value is None or (isinstance(value, str) and value.strip() == ""):
        return None
    number = float(value)
    if math.isnan(number):
        raise ValueError
    return number


def validate_inputs(age, gender, sport, country, height, limits: Limits) -> Result:
    errors, warnings = [], []

    try:
        age = _to_number(age)
    except ValueError:
        age = None
        errors.append("Age must be a number, for example 24.")
    else:
        if age is None:
            errors.append("Please enter the athlete's age.")
        elif not HARD_AGE[0] <= age <= HARD_AGE[1]:
            errors.append(f"Age must be between {HARD_AGE[0]} and {HARD_AGE[1]} years.")
        elif not limits.age[0] <= age <= limits.age[1]:
            warnings.append(f"The model only saw athletes aged {limits.age[0]:.0f} to {limits.age[1]:.0f}, "
                            "so treat this result with caution.")

    try:
        height = _to_number(height)          # optional: empty is fine
    except ValueError:
        height = None
        errors.append("Height must be a number in centimetres, for example 180 (or leave it empty).")
    else:
        if height is not None and not HARD_HEIGHT[0] <= height <= HARD_HEIGHT[1]:
            errors.append(f"Height must be between {HARD_HEIGHT[0]} and {HARD_HEIGHT[1]} cm (or leave it empty).")
            height = None
        elif height is not None and not limits.height[0] <= height <= limits.height[1]:
            warnings.append(f"The model only saw heights from {limits.height[0]:.0f} to {limits.height[1]:.0f} cm, "
                            "so treat this result with caution.")

    if gender not in limits.genders:
        errors.append("Please choose a gender: " + " or ".join(limits.genders) + ".")
    if sport not in limits.sports:
        errors.append("Please choose a sport from the list.")
    if country not in limits.countries:
        errors.append("Please choose a country from the list.")

    if sport in limits.sports and sport not in limits.sports_with_height and height is not None:
        warnings = [w for w in warnings if not w.startswith("The model only saw heights")]
        height = None

    if errors:
        return Result(ok=False, errors=errors, warnings=warnings)
    values = {"age": age, "gender": gender, "discipline": sport, "country_code": country,
              "height": float("nan") if height is None else height}
    return Result(ok=True, values=values, warnings=warnings)