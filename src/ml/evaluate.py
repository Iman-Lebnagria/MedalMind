# src/ml/evaluate.py
"""The same scores for every model, so runs in W&B are comparable.

Never judge by accuracy alone: ~82% of athletes win no medal, so "always no medal" is already 82% accurate.
"""
import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)


def evaluate(y_true, y_proba, threshold: float = 0.5) -> dict:
    """y_proba = predicted probability of a medal (model.predict_proba(X)[:, 1])."""
    y_true, y_proba = np.asarray(y_true), np.asarray(y_proba)
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": roc_auc_score(y_true, y_proba),
        "pr_auc": average_precision_score(y_true, y_proba),   # the main score for imbalanced data
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "threshold": float(threshold),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def best_threshold(y_true, y_proba) -> float:
    """Cut-off with the best F1. Choose it on the VALIDATION set, freeze it, then use it once on the test set."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    return float(thresholds[f1.argmax()])


def baseline_scores(y_true) -> dict:
    """What a model that learned nothing would score. A real model must clearly beat these."""
    p = float(np.mean(y_true))
    return {
        "medal_rate": p,
        "accuracy_always_no_medal": 1 - p,     # looks great, finds zero medallists
        "f1_always_no_medal": 0.0,
        "f1_always_medal": 2 * p / (1 + p),
        "pr_auc_random": p,                    # random ranking
        "roc_auc_random": 0.5,
    }