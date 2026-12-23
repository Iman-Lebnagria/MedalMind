# src/ml/sweep.py
"""W&B hyperparameter sweep for the XGBoost medal classifier.

    python -m src.ml.sweep --count 12
    python -m src.ml.sweep --count 12 --entity <team-or-user-name-in-the-W&B-URL>   # or: export WANDB_ENTITY=...

Every run trains on the TRAIN group, is scored on VALIDATION, and logs its settings, loss curve, scores and
top features to W&B. The TEST group is never touched here: it is used once, at the very end, for the final model.
Features and preprocessing come from src/ml/features.py, so the sweep tunes the same pipeline as the final model.
"""
import argparse
import os

import wandb
from xgboost import XGBClassifier

from src.config import SEED, WANDB_PROJECT
from src.ml.evaluate import best_threshold, evaluate
from src.ml.features import PREDICTION_FEATURES as FEATURE_COLS
from src.ml.features import create_prediction_preprocessor as build_preprocessor
from src.ml.split import TARGET, load_modelling_table, split_data

MEMBER = "iman"   # run names follow <member>-<model>-<purpose>


def make_sweep_config(base_weight: float) -> dict:
    """base_weight = non-medallists / medallists in train (about 4.4). It is the 'balanced' class weight."""
    base_weight = float(base_weight)
    return {
        "method": "bayes",
        "metric": {"name": "val_pr_auc", "goal": "maximize"},
        "parameters": {
            "max_depth": {"values": [2, 3, 4, 5, 6, 8]},
            "learning_rate": {"distribution": "log_uniform_values", "min": 0.01, "max": 0.3},
            "n_estimators": {"values": [100, 200, 300, 500]},
            "subsample": {"distribution": "uniform", "min": 0.6, "max": 1.0},
            "scale_pos_weight": {"values": [1.0, round(base_weight / 2, 2), round(base_weight, 2),
                                            round(base_weight * 1.5, 2)]},
        },
    }


def train_one(data, config=None):
    """One sweep run. Under `wandb.agent` the config comes from the sweep; in tests pass a dict."""
    train, val = data
    with wandb.init(config=config, job_type="sweep", tags=["xgboost", "sweep"]) as run:
        run.name = f"{MEMBER}-xgboost-sweep-{run.id[:4]}"
        cfg = run.config
        pre = build_preprocessor()
        X_train = pre.fit_transform(train[FEATURE_COLS])      # fitted on TRAIN only
        X_val = pre.transform(val[FEATURE_COLS])
        y_train, y_val = train[TARGET], val[TARGET]

        model = XGBClassifier(
            max_depth=int(cfg["max_depth"]), learning_rate=float(cfg["learning_rate"]),
            n_estimators=int(cfg["n_estimators"]), subsample=float(cfg["subsample"]),
            scale_pos_weight=float(cfg["scale_pos_weight"]),
            eval_metric="logloss", random_state=SEED, n_jobs=-1)
        model.fit(X_train, y_train, eval_set=[(X_train, y_train), (X_val, y_val)], verbose=False)

        # loss curves: the training error should keep falling; if the validation error rises, the model overfits
        curves = model.evals_result()
        for i, (tr, va) in enumerate(zip(curves["validation_0"]["logloss"], curves["validation_1"]["logloss"])):
            run.log({"iteration": i, "train_logloss": tr, "val_logloss": va})

        proba = model.predict_proba(X_val)[:, 1]
        threshold = best_threshold(y_val, proba)               # chosen on validation, never on test
        metrics = {f"val_{k}": v for k, v in evaluate(y_val, proba, threshold).items()}
        run.log(metrics)

        names = pre.get_feature_names_out()
        top = sorted(zip(names, model.feature_importances_), key=lambda x: -x[1])[:15]
        table = wandb.Table(data=[[str(n), float(v)] for n, v in top], columns=["feature", "importance"])
        run.log({"feature_importance": wandb.plot.bar(table, "feature", "importance", title="Top 15 features")})
        return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=12, help="number of runs (10-15 is enough)")
    parser.add_argument("--project", default=WANDB_PROJECT)
    parser.add_argument("--entity", default=os.environ.get("WANDB_ENTITY"),
                        help="W&B account or team that owns the project (the name in the project URL)")
    args = parser.parse_args()

    train, val, _test = split_data(load_modelling_table())
    base_weight = (train[TARGET] == 0).sum() / (train[TARGET] == 1).sum()
    sweep_id = wandb.sweep(make_sweep_config(base_weight), project=args.project, entity=args.entity)
    wandb.agent(sweep_id, function=lambda: train_one((train, val)), project=args.project,
                entity=args.entity, count=args.count)


if __name__ == "__main__":
    main()