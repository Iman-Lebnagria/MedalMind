# src/ml/train.py
"""XGBoost medal classifier, tracked in W&B.

    python -m src.ml.train                  # quick run: scores train and validation only
    python -m src.ml.train --member iman    # run name becomes iman-xgboost-baseline (default member: fatima)
    python -m src.ml.train --final          # ALSO scores the test set. Do this once, for the final model.
    python -m src.ml.train --log-model      # also uploads the model to W&B and links it to the Model Registry

Run it from the project folder (the one that contains app.py).
"""
import argparse

import joblib
import numpy as np
import wandb
import xgboost as xgb
from sklearn.inspection import permutation_importance
from sklearn.pipeline import make_pipeline

from src.config import ROOT, SEED
from src.ml.evaluate import baseline_scores, best_threshold, evaluate
from src.ml.features import PREDICTION_FEATURES, create_prediction_preprocessor
from src.ml.split import TARGET, load_modelling_table, split_data
from src.monitoring.wandb_logger import start_run

MODEL_PATH = ROOT / "models" / "model.joblib"
REGISTRY_PATH = "wandb-registry-model/medalmind-xgboost"
CLASS_NAMES = ["no medal", "medal"]
PLAIN_NAMES = {"age": "Age", "height": "Height", "weight": "Weight",
               "gender": "Gender", "discipline": "Sport", "country_code": "Country"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--member", default="fatima", help="who runs it; run names are <member>-<model>-<purpose>")
    ap.add_argument("--purpose", default="baseline", help="goes into the W&B run name")
    ap.add_argument("--final", action="store_true", help="also score the test set (once, for the final model)")
    ap.add_argument("--log-model", action="store_true", help="upload the saved model to W&B and register it")
    args = ap.parse_args()

    # 1. The shared group split, made BEFORE anything is learned from the data
    train, val, test = split_data(load_modelling_table())
    y_train, y_val, y_test = (part[TARGET].astype(int) for part in (train, val, test))

    # 2. Israe's preprocessing recipe (fill gaps, scale numbers, one-hot the categories), fitted on TRAIN only
    preprocessor = create_prediction_preprocessor().fit(train[PREDICTION_FEATURES])
    X_train, X_val, X_test = (preprocessor.transform(part[PREDICTION_FEATURES]) for part in (train, val, test))

    # 3. Model, with the settings of the best run on the group split (sweep x6yadqwm, run
    #    iman-xgboost-sweep-fene: val PR-AUC 0.314, F1 0.357; random PR-AUC is about 0.18).
    n_pos = int((y_train == 1).sum())
    params = dict(
        n_estimators=100, max_depth=8, learning_rate=0.227963, subsample=0.716568,
        scale_pos_weight=4.44, eval_metric="logloss", random_state=SEED, n_jobs=-1,
    )
    run = start_run(
        name=f"{args.member}-xgboost-{args.purpose}",
        config={**params, "features": PREDICTION_FEATURES, "n_train": len(train), "n_val": len(val),
                "n_test": len(test), "train_medal_rate": n_pos / len(y_train)},
    )
    model = xgb.XGBClassifier(**params)
    model.fit(X_train, y_train, eval_set=[(X_train, y_train), (X_val, y_val)], verbose=False)

    # 4. The loss curve: the error after every boosting round, on train and on validation
    curves = model.evals_result()
    for i, (tr, va) in enumerate(zip(curves["validation_0"]["logloss"], curves["validation_1"]["logloss"])):
        run.log({"train_logloss": tr, "val_logloss": va}, step=i)
    run.summary["best_round"] = int(np.argmin(curves["validation_1"]["logloss"]))   # round with the lowest validation loss

    # 5. Validation: choose the cut-off here, then freeze it
    val_proba = model.predict_proba(X_val)[:, 1]
    threshold = best_threshold(y_val, val_proba)
    val_scores = evaluate(y_val, val_proba, threshold)
    run.summary.update({f"val_{k}": v for k, v in val_scores.items()})
    run.summary.update({f"baseline_{k}": v for k, v in baseline_scores(y_val).items()})
    run.log({"val_confusion_matrix": wandb.plot.confusion_matrix(
        y_true=y_val.tolist(), preds=(val_proba >= threshold).astype(int).tolist(), class_names=CLASS_NAMES)})

    # 6. Which inputs matter? Shuffle one input at a time on validation and measure the drop in PR-AUC
    result = permutation_importance(
        make_pipeline(preprocessor, model), val[PREDICTION_FEATURES], y_val,
        scoring="average_precision", n_repeats=10, random_state=SEED)
    importance = dict(zip(PREDICTION_FEATURES, result.importances_mean.tolist()))
    table = wandb.Table(columns=["feature", "importance"],
                        data=[[PLAIN_NAMES.get(f, f), v] for f, v in importance.items()])
    run.log({"feature_importance": wandb.plot.bar(table, "feature", "importance",
                                                  title="Drop in PR-AUC when shuffled")})

    # 7. Test set: only for the final model, with the threshold already frozen
    test_scores = None
    if args.final:
        test_proba = model.predict_proba(X_test)[:, 1]
        test_scores = evaluate(y_test, test_proba, threshold)
        run.summary.update({f"test_{k}": v for k, v in test_scores.items()})
        run.log({"test_confusion_matrix": wandb.plot.confusion_matrix(
            y_true=y_test.tolist(), preds=(test_proba >= threshold).astype(int).tolist(), class_names=CLASS_NAMES)})

    # 8. Save everything the app needs in ONE file: the model, the fitted preprocessor and the threshold
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "preprocessor": preprocessor, "threshold": threshold,
                 "feature_names": PREDICTION_FEATURES, "importance": importance,
                 "metrics": {"val": val_scores, "test": test_scores}}, MODEL_PATH)
    if args.log_model:
        artifact = wandb.Artifact("medalmind-xgboost", type="model",
                                  metadata={"val": val_scores, "test": test_scores})
        artifact.add_file(str(MODEL_PATH))
        logged = run.log_artifact(artifact)
        run.link_artifact(logged, REGISTRY_PATH)
    run.finish()

    keys = ("pr_auc", "roc_auc", "f1", "precision", "recall")
    print(f"medal rate in train: {n_pos / len(y_train):.1%} | threshold (chosen on validation): {threshold:.3f}")
    print("validation:", {k: round(v, 3) for k, v in val_scores.items() if k in keys})
    base = baseline_scores(y_val)
    print("always-no-medal baseline: accuracy", round(base["accuracy_always_no_medal"], 3),
          "| random PR-AUC", round(base["pr_auc_random"], 3))
    print("importance (drop in PR-AUC):", {PLAIN_NAMES.get(f, f): round(v, 3) for f, v in importance.items()})
    if test_scores:
        print("TEST:", {k: round(v, 3) for k, v in test_scores.items() if k in keys})
    print("saved:", MODEL_PATH)


if __name__ == "__main__":
    main()