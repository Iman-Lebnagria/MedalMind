# src/ml/split.py
"""One shared train / validation / test split, so everyone evaluates on exactly the same athletes.

    from src.ml.split import load_modelling_table, split_data
    train, val, test = split_data(load_modelling_table())
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import SEED
from src.data.load_data import load_processed

TARGET = "won_medal"


def load_modelling_table() -> pd.DataFrame:
    """Real competitors with a clear medal label (alternates and unclear team-event rows are left out)."""
    athletes, _ = load_processed()
    return athletes[athletes["is_competitor"] & ~athletes["label_unclear"]].reset_index(drop=True)


def split_data(df: pd.DataFrame, val_size: float = 0.15, test_size: float = 0.15, seed: int = SEED):
    """Stratified split (same medal share in every part). Do this BEFORE fitting any encoder or scaler."""
    train, rest = train_test_split(df, test_size=val_size + test_size, stratify=df[TARGET], random_state=seed)
    val, test = train_test_split(rest, test_size=test_size / (val_size + test_size),
                                 stratify=rest[TARGET], random_state=seed)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


if __name__ == "__main__":
    for name, part in zip(("train", "val", "test"), split_data(load_modelling_table())):
        print(f"{name:5s} {len(part):6d} athletes | medal rate {part[TARGET].mean():.1%}")