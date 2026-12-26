# Model card: MedalMind medal classifier

## What it does
Given an athlete's age, height, gender, sport and country, the model returns a **score** and a yes/no answer: "medal likely" or "medal not likely". It is a screening tool built for a university project on the Paris 2024 Olympics data. The score is **not** a real probability of winning, and it is not meant for betting, selection or any decision about a real person.

## Model
- XGBoost classifier (gradient-boosted decision trees).
- Settings come from the best run of our hyperparameter sweep (sweep `x6yadqwm`, run `iman-xgboost-sweep-fene`): 100 trees, max depth 8, learning rate 0.228, subsample 0.717, `scale_pos_weight` 4.44 (to cope with the imbalance, because only about 19% of athletes are medallists).
- Preprocessing: median fill and scaling for numbers, most-frequent fill and one-hot encoding for categories, fitted on the training set only.
- Registered in the W&B Model Registry as `medalmind-xgboost:v0` (created by run `iman-xgboost-final`). The same file is stored in the repo as `models/model.joblib`.

## Data
- Athletes and medallists tables of the Paris 2024 Olympics (`data/processed`).
- Label `won_medal` = 1 if the athlete appears in the medallists table.
- Only real competitors with a clear label are used. Alternates and unclear team-event rows are left out.
- Inputs: age, height, gender, sport (discipline), country code. Weight is not used.
- Medal-derived columns (number of medals, gold, silver, bronze, best medal) are never used as inputs, because that would leak the answer.

## How it was trained and evaluated
- Train / validation / test split made before any preprocessing is fitted, with a fixed seed (42).
- The decision threshold was chosen on the validation set and then frozen.
- The test set was scored once, for the final model.
- We report PR-AUC, ROC-AUC, F1, precision and recall. Accuracy is misleading here: always answering "no medal" is right about 81% of the time.

## Results (test set, 1,651 athletes, 308 medallists)
| Metric | Value |
|---|---|
| PR-AUC | 0.249 (random guessing: about 0.187) |
| ROC-AUC | 0.602 (random guessing: 0.5) |
| F1 | 0.331 |
| Precision | 0.209 |
| Recall | 0.795 |
| Threshold | 0.122 |

Confusion matrix at the threshold: 245 medallists found, 63 missed, 928 false alarms, 415 correct "no medal".

**Reading these numbers honestly:** the model is only modestly better than random guessing. At this threshold it finds about 80% of the medallists, but only about 1 in 5 of its "medal likely" answers is correct. Validation PR-AUC was higher (about 0.31) than test (0.249), which is normal after choosing settings on validation.

## Limitations
- Age, height, gender, sport and country carry little information about who wins. Most of the signal comes from country and sport, so the model reflects the history of strong nations and sports, not individual ability.
- It has no information about performance, ranking, training or injuries.
- It was trained on one Games, so it may not generalise to other years.
- The threshold favours catching medallists (high recall) at the cost of many false alarms.
- SHAP explanations and feature importance describe how the model behaves. They do not show cause and effect.

## Monitoring
- Every prediction in the AI tab is logged to W&B (inputs, score, label, threshold).
- Thumbs up / thumbs down feedback is logged as well.
- A drift check (`src/monitoring/drift.py`) compares the logged inputs with the training data and writes a report to W&B. It checks inputs only: live visitors do not tell us the true result, so accuracy cannot be monitored.

## Team
Iman (data and analytics), Fatima (ML and MLOps), Israe (app and deployment).