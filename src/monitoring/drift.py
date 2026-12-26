# src/monitoring/drift.py
"""Drift check: do the inputs people type into the live app still look like the training data?

    python -m src.monitoring.drift               # needs at least 5 logged predictions
    python -m src.monitoring.drift --min-n 20    # stricter

It reads the W&B runs created by the AI tab (job type "prediction"), compares their inputs
with the TRAINING table, and logs the result to a W&B run called fatima-drift-check.
It looks at inputs only: live visitors never tell us the true outcome, so we cannot check accuracy.
"""
import argparse

import pandas as pd
import wandb
from scipy.stats import ks_2samp

from src.config import WANDB_PROJECT
from src.ml.features import PREDICTION_FEATURES
from src.ml.split import load_modelling_table, split_data
from src.monitoring.wandb_logger import ENTITY, start_run

NUMERIC = ["age", "height"]
MIX = ["gender"]                          # few categories: compare the mix (share of each value)
UNSEEN = ["discipline", "country_code"]   # many categories: with few live rows the mix is noise, so ask "is it new?"
KS_P_LIMIT = 0.05      # numbers: drift if the two samples are very unlikely to come from the same distribution
TVD_LIMIT = 0.30       # gender: drift if more than 30% of the share has moved to the other value
UNSEEN_LIMIT = 0.05    # sport / country: drift if more than 5% of live values never appeared in training


def category_shift(train_col: pd.Series, live_col: pd.Series) -> float:
    """Total variation distance: 0 = same mix of categories, 1 = completely different."""
    a = train_col.value_counts(normalize=True)
    b = live_col.value_counts(normalize=True)
    keys = a.index.union(b.index)
    return float(0.5 * (a.reindex(keys, fill_value=0) - b.reindex(keys, fill_value=0)).abs().sum())


def compute_drift(train: pd.DataFrame, live: pd.DataFrame) -> pd.DataFrame:
    """One row per input: how different is the live data from the training data?"""
    rows = []
    for col in NUMERIC:
        t, l = train[col].dropna(), pd.to_numeric(live[col], errors="coerce").dropna()
        if len(l) == 0:
            continue
        stat, p = ks_2samp(t, l)
        rows.append({"input": col, "test": "KS (numbers)", "score": float(stat), "p_value": float(p),
                     "train_mean": float(t.mean()), "live_mean": float(l.mean()),
                     "drift": bool(p < KS_P_LIMIT)})
    for col in MIX:
        l = live[col].dropna()
        if len(l) == 0:
            continue
        score = category_shift(train[col].dropna(), l)
        rows.append({"input": col, "test": "TVD (mix of values)", "score": score, "p_value": None,
                     "train_mean": None, "live_mean": None, "drift": bool(score > TVD_LIMIT)})
    for col in UNSEEN:
        l = live[col].dropna()
        if len(l) == 0:
            continue
        score = float((~l.isin(set(train[col].dropna()))).mean())
        rows.append({"input": col, "test": "share never seen in training", "score": score, "p_value": None,
                     "train_mean": None, "live_mean": None, "drift": bool(score > UNSEEN_LIMIT)})
    return pd.DataFrame(rows)


def fetch_live_inputs() -> pd.DataFrame:
    """The inputs of every prediction logged by the AI tab (one W&B run per prediction)."""
    api = wandb.Api()
    runs = api.runs(f"{ENTITY}/{WANDB_PROJECT}", filters={"jobType": "prediction"})
    rows = []
    for run in runs:
        s = run.summary
        rows.append({c: s.get(f"input/{c}") for c in PREDICTION_FEATURES})
    return pd.DataFrame(rows, columns=PREDICTION_FEATURES)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-n", type=int, default=5, help="fewest live predictions needed to run the check")
    ap.add_argument("--member", default="fatima")
    args = ap.parse_args()

    train, _, _ = split_data(load_modelling_table())
    live = fetch_live_inputs()
    print(f"live predictions found: {len(live)}")
    if len(live) < args.min_n:
        print(f"Not enough data: need at least {args.min_n}. Make more predictions in the app and run again.")
        return

    result = compute_drift(train, live)
    print(result.round(3).to_string(index=False))

    run = start_run(name=f"{args.member}-drift-check", job_type="monitoring", tags=["drift"],
                    config={"n_live": len(live), "n_train": len(train),
                            "ks_p_limit": KS_P_LIMIT, "tvd_limit": TVD_LIMIT})
    table = wandb.Table(dataframe=result.fillna(-1))
    run.log({"drift_table": table,
             "drift_scores": wandb.plot.bar(table, "input", "score", title="Drift score per input (0 = same as training)")})
    run.summary["n_inputs_drifted"] = int(result["drift"].sum())
    run.summary["any_drift"] = bool(result["drift"].any())
    run.finish()
    print("any drift:", bool(result["drift"].any()))


if __name__ == "__main__":
    main()