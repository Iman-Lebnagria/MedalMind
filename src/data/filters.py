# src/data/filters.py
"""The ONE filter function every tab calls. Empty / None selection means "no filter" for that field."""
import pandas as pd


def filter_data(df: pd.DataFrame, nocs=None, sports=None, medals=None) -> pd.DataFrame:
    """nocs: list of country codes, sports: list of discipline names, medals: list of Gold/Silver/Bronze.

    Works on both tables. The medal filter only applies to the medals table (it has a `medal` column);
    the athletes table has `best_medal` instead and is not cut by it, so non-medallists never disappear.
    """
    out = df
    if nocs:
        out = out[out["country_code"].isin(nocs)]
    if sports:
        out = out[out["discipline"].isin(sports)]
    if medals and "medal" in out.columns:
        out = out[out["medal"].isin(medals)]
    return out