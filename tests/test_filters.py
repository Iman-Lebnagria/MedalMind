"""Tests for filter_data(df, nocs, sports, medals) - the function every tab depends on.

Run from the repo root:   python -m pytest tests/test_filters.py
Covers the traps from the plan: empty selection, everything selected, one country, zero matching rows.
"""
import pandas as pd
import pytest

from src.config import MEDAL_ORDER
from src.data.filters import filter_data

GOLD, SILVER, BRONZE = MEDAL_ORDER


@pytest.fixture
def df():
    return pd.DataFrame({
        "country":      ["France", "France",   "USA",      "USA",       "Japan"],
        "country_code": ["FRA",    "FRA",      "USA",      "USA",       "JPN"],
        "discipline":   ["Judo",   "Swimming", "Swimming", "Athletics", "Judo"],
        "medal":        [GOLD,     SILVER,     GOLD,       BRONZE,      BRONZE],
    })


@pytest.mark.parametrize("empty", [[], None])
def test_empty_country_and_sport_mean_all(df, empty):
    """The UI says 'empty = all': no country and no sport selected must keep every row."""
    out = filter_data(df, empty, empty, MEDAL_ORDER)
    assert len(out) == len(df)


def test_everything_selected_returns_all_rows(df):
    out = filter_data(df, list(df["country_code"].unique()), list(df["discipline"].unique()), MEDAL_ORDER)
    pd.testing.assert_frame_equal(out.reset_index(drop=True), df.reset_index(drop=True))


def test_single_country(df):
    out = filter_data(df, ["FRA"], [], MEDAL_ORDER)
    assert len(out) == 2
    assert set(out["country_code"]) == {"FRA"}


def test_two_countries(df):
    out = filter_data(df, ["FRA", "JPN"], [], MEDAL_ORDER)
    assert set(out["country_code"]) == {"FRA", "JPN"}
    assert len(out) == 3


def test_single_sport(df):
    out = filter_data(df, [], ["Judo"], MEDAL_ORDER)
    assert set(out["discipline"]) == {"Judo"}
    assert len(out) == 2


def test_country_and_sport_together(df):
    out = filter_data(df, ["FRA"], ["Swimming"], MEDAL_ORDER)
    assert len(out) == 1
    assert out.iloc[0]["country_code"] == "FRA" and out.iloc[0]["discipline"] == "Swimming"


def test_single_medal_type(df):
    out = filter_data(df, [], [], [GOLD])
    assert set(out["medal"]) == {GOLD}
    assert len(out) == 2


def test_no_match_returns_empty_frame_with_same_columns(df):
    """Zero rows is the classic trap: the tabs must get an empty DataFrame, not an error."""
    out = filter_data(df, ["XXX"], [], MEDAL_ORDER)
    assert isinstance(out, pd.DataFrame)
    assert out.empty
    assert list(out.columns) == list(df.columns)


def test_unknown_country_next_to_a_real_one_is_ignored(df):
    out = filter_data(df, ["FRA", "XXX"], [], MEDAL_ORDER)
    assert set(out["country_code"]) == {"FRA"}


def test_country_and_sport_that_never_meet_gives_empty(df):
    out = filter_data(df, ["JPN"], ["Athletics"], MEDAL_ORDER)
    assert out.empty


@pytest.mark.parametrize("empty", [[], None])
def test_no_medal_type_means_no_medal_filter(df, empty):
    """Empty / None medal selection is 'no filter', exactly like country and sport."""
    assert len(filter_data(df, [], [], empty)) == len(df)


def test_called_with_only_the_table_returns_everything(df):
    assert len(filter_data(df)) == len(df)


def test_medal_filter_does_not_cut_the_athletes_table(df):
    """The athletes table has `best_medal`, not `medal`: non-medallists must never disappear."""
    athletes = df.drop(columns="medal").assign(best_medal=[GOLD, None, GOLD, None, BRONZE])
    out = filter_data(athletes, [], [], [GOLD])
    assert len(out) == len(athletes)


def test_country_and_sport_filters_still_work_on_the_athletes_table(df):
    athletes = df.drop(columns="medal").assign(best_medal=[GOLD, None, GOLD, None, BRONZE])
    out = filter_data(athletes, ["USA"], ["Swimming"], [GOLD])
    assert len(out) == 1
    assert out.iloc[0]["country_code"] == "USA"


def test_input_dataframe_is_not_modified(df):
    before = df.copy()
    filter_data(df, ["FRA"], ["Judo"], [GOLD])
    pd.testing.assert_frame_equal(df, before)