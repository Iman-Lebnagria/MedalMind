# src/data/load_data.py
"""Read the raw Paris 2024 CSVs, clean them and build the two tables the whole project uses:

    athletes  one row per athlete  (Tab 3, the model, the athlete KPIs)
    medals    one row per medal    (Tabs 1-2, the medal KPIs)  -> team medals count ONCE

Run from the repo root:   python -m src.data.load_data
"""
import ast
import pandas as pd

from src.config import RAW_DIR, PROCESSED_DIR, GAMES_START
from src.data.continents import noc_to_continent

MEDAL_RANK = {"Gold Medal": 3, "Silver Medal": 2, "Bronze Medal": 1}
MEDAL_SHORT = {"Gold Medal": "Gold", "Silver Medal": "Silver", "Bronze Medal": "Bronze"}
RANK_TO_NAME = {3: "Gold", 2: "Silver", 1: "Bronze"}


def _parse_list(value):
    """The CSV stores lists as text, e.g. "['Wrestling']". Turn them back into real lists."""
    if not isinstance(value, str):
        return []
    try:
        parsed = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return []
    return parsed if isinstance(parsed, list) else []


def build_athletes() -> pd.DataFrame:
    a = pd.read_csv(RAW_DIR / "athletes.csv")

    # In this dataset 0 means "unknown" for height and weight, not a real value.
    for col in ("height", "weight"):
        a[col] = a[col].where(a[col] > 0)

    # Age on the opening day of the Games.
    birth = pd.to_datetime(a["birth_date"], errors="coerce")
    a["age"] = (pd.Timestamp(GAMES_START) - birth).dt.days / 365.25

    # disciplines is a text list; keep the first one as the main sport.
    a["discipline_list"] = a["disciplines"].apply(_parse_list)
    a["discipline"] = a["discipline_list"].str[0]
    a["n_disciplines"] = a["discipline_list"].str.len()

    # Only real competitors are used for the model (no alternates, no athletes marked not current).
    a["is_competitor"] = (a["function"] == "Athlete") & (a["current"] == True)  # noqa: E712

       # Medal label from medallists.csv (one row per athlete per medal).
    m_all = pd.read_csv(RAW_DIR / "medallists.csv")
    m = m_all[m_all["is_medallist"] == True]  # noqa: E712
    m = m.assign(rank=m["medal_type"].map(MEDAL_RANK))
    per_athlete = m.groupby("code_athlete").agg(n_medals=("rank", "size"), best_rank=("rank", "max"))

    # Team-event members flagged is_medallist=False (reserves? heat-only runners?). Their label is unclear,
    # so the model leaves them out instead of forcing them to 0 or 1.
    unclear = set(m_all.loc[m_all["is_medallist"] == False, "code_athlete"]) - set(per_athlete.index)  # noqa: E712
    a["label_unclear"] = a["code"].isin(unclear)

    a = a.merge(per_athlete, left_on="code", right_index=True, how="left")
    a["n_medals"] = a["n_medals"].fillna(0).astype(int)
    a["won_medal"] = (a["n_medals"] > 0).astype(int)           # <- the model target
    a["best_medal"] = a["best_rank"].map(RANK_TO_NAME)         # Gold / Silver / Bronze / NaN
    a["continent"] = a["country_code"].apply(noc_to_continent)

    # Gold / silver / bronze count per athlete (the medal tiles of the profile card).
    # Medal-derived like n_medals and won_medal: never use these as model features.
    medal_counts = (m.assign(medal=m["medal_type"].map(MEDAL_SHORT))
                    .groupby(["code_athlete", "medal"]).size().unstack(fill_value=0)
                    .reindex(columns=list(MEDAL_SHORT.values()), fill_value=0))
    medal_counts.columns = ["gold", "silver", "bronze"]
    a = a.merge(medal_counts, left_on="code", right_index=True, how="left")
    a[["gold", "silver", "bronze"]] = a[["gold", "silver", "bronze"]].fillna(0).astype(int)

    # The coach text comes with HTML (<br>); keep plain text so the profile card shows it cleanly.
    a["coach"] = (a["coach"].fillna("")
                  .str.replace(r"<br\s*/?>", " · ", regex=True)
                  .str.replace(r"<[^>]+>", "", regex=True)
                  .str.replace(r"\s+", " ", regex=True)
                  .str.strip(" ·").replace("", pd.NA))

    # A unique text for the athlete search box (a few names appear twice). Use `code` as the value.
    a["label"] = a["name"] + " (" + a["country_code"] + ", " + a["discipline"].fillna("n/a") + ")"

    keep = ["code", "name", "label", "gender", "country_code", "country", "continent", "height", "weight", "age",
            "discipline", "n_disciplines", "coach", "function", "is_competitor",
            "n_medals", "gold", "silver", "bronze", "best_medal", "won_medal", "label_unclear"]
    return a[keep]


def build_medals() -> pd.DataFrame:
    """One row per medal (a team medal is ONE row). Use this, not medallists.csv, to count medals."""
    mm = pd.read_csv(RAW_DIR / "medals.csv")
    mm["medal"] = mm["medal_type"].map(MEDAL_SHORT)
    mm["continent"] = mm["country_code"].apply(noc_to_continent)
    return mm[["medal", "medal_date", "name", "gender", "discipline", "event", "event_type",
               "code", "country_code", "country", "continent"]]


def load_processed() -> tuple[pd.DataFrame, pd.DataFrame]:
    """What the app calls at startup."""
    return (pd.read_csv(PROCESSED_DIR / "athletes.csv"), pd.read_csv(PROCESSED_DIR / "medals.csv"))


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    athletes, medals = build_athletes(), build_medals()
    athletes.to_csv(PROCESSED_DIR / "athletes.csv", index=False)
    medals.to_csv(PROCESSED_DIR / "medals.csv", index=False)

    comp = athletes[athletes["is_competitor"]]
    print(f"athletes: {len(athletes)} rows, competitors: {len(comp)}, medallists among them: {comp['won_medal'].sum()} "
          f"({comp['won_medal'].mean():.1%})")
    print("height known:", f"{comp['height'].notna().mean():.1%}", "| weight known:", f"{comp['weight'].notna().mean():.1%}",
          "| age known:", f"{comp['age'].notna().mean():.1%}")
    print("medals:", len(medals), medals["medal"].value_counts().to_dict())
    print("medal tiles add up to n_medals:", bool((athletes[["gold", "silver", "bronze"]].sum(axis=1) == athletes["n_medals"]).all()),
          "| search labels unique:", athletes["label"].is_unique)
    print("sport names in medals but not in athletes:", sorted(set(medals["discipline"]) - set(athletes["discipline"].dropna())))
    print("unmapped continent codes:", sorted(athletes.loc[athletes["continent"] == "Other", "country_code"].unique()))


if __name__ == "__main__":
    main()