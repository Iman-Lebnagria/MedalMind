# Evaluation protocol

**Task:** binary classification. Will an athlete win a medal at Paris 2024? Target: `won_medal`.

**Population:** 10,903 competitors with a clear label (`is_competitor` and not `label_unclear`). 18.4% won a medal.

**Features:** age, gender, sport, country, height (cm, optional). Never used: weight (97% missing) and any
medal column (`n_medals`, `best_medal`, `won_medal`, `is_medallist`), which would leak the answer.

**Split:** stratified 70 / 15 / 15, seed 42, from `src/ml/split.py` (7,632 / 1,635 / 1,636 athletes). The split
happens before any encoder, scaler or imputer is fitted, and every transformer is fitted on train only.

**Imbalance:** class weights (`scale_pos_weight` about 4.4 = non-medallists / medallists, computed on train).

**Metrics** (from `src/ml/evaluate.py`): PR-AUC (main score), ROC-AUC, F1, precision, recall and the confusion
matrix. Accuracy is never reported alone.

**Baselines to beat:** "always no medal" is about 82% accurate with F1 = 0; a random ranking has PR-AUC about 0.18
and ROC-AUC 0.5.

**Model selection:** compare runs on validation PR-AUC and F1.

**Threshold:** chosen on the validation set (best F1), then frozen. The test set is used once, at the end.

**Limits:** teammates in team sports share a label, so scores are likely optimistic. Height is known only for
some sports. The model sees nothing about form or training, so performance is expected to be modest.

**Logged to W&B for every run:** configuration, metrics, confusion matrix, loss curve, feature importance and the
dataset artifact version.