"""
metrics.py
----------
Evaluation metrics used everywhere in the project. We report several
because plain accuracy is misleading on imbalanced data.
"""
from __future__ import annotations
from typing import Dict
import numpy as np
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_recall_fscore_support,
    confusion_matrix,
)


def logits_to_pred(logits: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    prob = 1.0 / (1.0 + np.exp(-logits))
    return (prob >= threshold).astype(int)


def compute_metrics(y_true: np.ndarray, logits: np.ndarray) -> Dict[str, float]:
    y_pred = logits_to_pred(logits)
    acc = accuracy_score(y_true, y_pred)
    bal = balanced_accuracy_score(y_true, y_pred)
    # positive class is "not_ok" — that's the one we really care about
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=1, zero_division=0)
    return {
        "accuracy": float(acc),
        "error_rate": float(1.0 - acc),
        "balanced_accuracy": float(bal),
        "precision_notok": float(p),
        "recall_notok": float(r),
        "f1_notok": float(f1),
    }


def confusion(y_true: np.ndarray, logits: np.ndarray) -> np.ndarray:
    return confusion_matrix(y_true, logits_to_pred(logits), labels=[0, 1])
