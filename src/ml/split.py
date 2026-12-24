# src/ml/split.py
"""One shared train / validation / test split, so everyone evaluates on exactly the same athletes.

    from src.ml.split import load_modelling_table, split_data
    train, val, test = split_data(load_modelling_table())
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.config import SEED
from src.data.load_data import load_processed

TARGET = "won_medal"


def load_modelling_table() -> pd.DataFrame:
    """Real competitors with a clear medal label (alternates and unclear team-event rows are left out)."""
    athletes, _ = load_processed()
    return athletes[athletes["is_competitor"] & ~athletes["label_unclear"]].reset_index(drop=True)


def split_data(df: pd.DataFrame, seed: int = SEED):
    """~70/15/15, same medal share in every part. Athletes of one country + sport + gender stay in ONE part,
    so a team result cannot leak from train into validation or test. Do this BEFORE fitting any encoder."""
    groups = df[["country_code", "discipline", "gender"]].astype(str).agg("|".join, axis=1)
    cv = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed)   # 20 folds of ~5% each
    folds = [idx for _, idx in cv.split(df, df[TARGET].astype(int), groups)]

    def part(selected):
        return df.iloc[np.concatenate(selected)].reset_index(drop=True)

    return part(folds[6:]), part(folds[:3]), part(folds[3:6])   # train 14 folds, val 3, test 3


if __name__ == "__main__":
    for name, part in zip(("train", "val", "test"), split_data(load_modelling_table())):
        print(f"{name:5s} {len(part):6d} athletes | medal rate {part[TARGET].mean():.1%}")