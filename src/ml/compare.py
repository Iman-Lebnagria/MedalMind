# src/ml/compare.py
"""Compare models on the SAME split and features, scored on VALIDATION only (the test set is never used).

    python -m src.ml.compare
"""
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
import wandb

from src.config import SEED
from src.ml.evaluate import best_threshold, evaluate
from src.ml.features import PREDICTION_FEATURES, create_prediction_preprocessor
from src.ml.split import TARGET, load_modelling_table, split_data
from src.monitoring.wandb_logger import start_run

MEMBER = "iman"


def make_models(weight: float) -> dict:
    """weight = non-medallists / medallists in train, so every model gets class weights."""
    models = {
        "logreg": LogisticRegression(class_weight="balanced", max_iter=2000),
        "randomforest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced",
                                               random_state=SEED, n_jobs=-1),
        "xgboost": XGBClassifier(n_estimators=100, max_depth=8, learning_rate=0.227963, subsample=0.716568,
                                 scale_pos_weight=4.44, eval_metric="logloss", random_state=SEED, n_jobs=-1),
    }
    try:
        from lightgbm import LGBMClassifier          # optional: skipped if not installed
        models["lightgbm"] = LGBMClassifier(scale_pos_weight=weight, random_state=SEED, verbose=-1)
    except ImportError:
        pass
    return models


def main() -> None:
    train, val, _test = split_data(load_modelling_table())
    y_train, y_val = train[TARGET].astype(int), val[TARGET].astype(int)
    pre = create_prediction_preprocessor()
    X_train = pre.fit_transform(train[PREDICTION_FEATURES])     # fitted on TRAIN only
    X_val = pre.transform(val[PREDICTION_FEATURES])

    rows = []
    for name, model in make_models((y_train == 0).sum() / (y_train == 1).sum()).items():
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_val)[:, 1]
        s = evaluate(y_val, proba, best_threshold(y_val, proba))
        rows.append([name, s["pr_auc"], s["roc_auc"], s["f1"], s["precision"], s["recall"]])
        print(f"{name:13s} PR-AUC {s['pr_auc']:.3f} | ROC-AUC {s['roc_auc']:.3f} | F1 {s['f1']:.3f}")

    run = start_run(name=f"{MEMBER}-all-compare", config={"features": PREDICTION_FEATURES},
                    job_type="compare", tags=["compare"])
    table = wandb.Table(columns=["model", "pr_auc", "roc_auc", "f1", "precision", "recall"], data=rows)
    run.log({"model_comparison": table,
             "pr_auc_by_model": wandb.plot.bar(table, "model", "pr_auc", title="Validation PR-AUC by model")})
    run.finish()


if __name__ == "__main__":
    main()