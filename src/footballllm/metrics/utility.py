"""Classification metrics on the real holdout / test set."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)


def classification_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "auc":      float(roc_auc_score(y_true, y_prob)),
        "ap":       float(average_precision_score(y_true, y_prob)),
        "logloss":  float(log_loss(y_true, np.clip(y_prob, 1e-6, 1 - 1e-6))),
        "brier":    float(brier_score_loss(y_true, y_prob)),
        "acc":      float(accuracy_score(y_true, y_pred)),
        "f1":       float(f1_score(y_true, y_pred)),
    }
