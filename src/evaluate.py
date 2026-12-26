"""Evaluation metrics for credit risk classification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

POSITIVE_LABEL = 1  # 1 == "bad" == default

CV_METRIC_KEYS = ["roc_auc", "pr_auc", "brier", "ks", "recall_at_p50"]


@dataclass
class EvaluationResult:
    """All metrics and confusion matrix for one evaluation."""

    name: str
    metrics: dict[str, float]
    confusion: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "metrics": self.metrics,
            "confusion": self.confusion.tolist(),
        }


def ks_statistic(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """Compute Kolmogorov-Smirnov statistic (max |TPR - FPR|)."""
    y_true = np.asarray(y_true)
    if len(np.unique(y_true)) < 2:
        return 0.0
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    return float(np.max(np.abs(tpr - fpr)))


def recall_at_precision(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    min_precision: float = 0.50,
) -> float:
    """Return maximum recall achievable with precision >= ``min_precision``."""
    y_true = np.asarray(y_true)
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    # Exclude the final sentinel point (precision=1.0, recall=0.0) when checking
    # achievable operating points; if none reach min_precision, recall is 0.0.
    valid = precision[:-1] >= min_precision
    if not np.any(valid):
        return 0.0
    return float(np.max(recall[:-1][valid]))


def compute_probability_metrics(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray,
    min_precision: float = 0.50,
) -> dict[str, float]:
    """Compute threshold-free and fixed-precision metrics from probabilities."""
    y_arr = np.asarray(y_true)
    proba = np.asarray(y_proba, dtype=float)
    return {
        "roc_auc": float(roc_auc_score(y_arr, proba)),
        "pr_auc": float(average_precision_score(y_arr, proba)),
        "brier": float(brier_score_loss(y_arr, proba)),
        "ks": ks_statistic(y_arr, proba),
        "recall_at_p50": recall_at_precision(y_arr, proba, min_precision=min_precision),
    }


def compute_threshold_metrics(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute confusion matrix and per-class/overall metrics at ``threshold``."""
    y_arr = np.asarray(y_true)
    y_pred = (np.asarray(y_proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_arr, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "accuracy": float(accuracy_score(y_arr, y_pred)),
        "bad_precision": float(precision_score(y_arr, y_pred, pos_label=1, zero_division=0)),
        "bad_recall": float(recall_score(y_arr, y_pred, pos_label=1, zero_division=0)),
        "bad_f1": float(f1_score(y_arr, y_pred, pos_label=1, zero_division=0)),
        "good_precision": float(precision_score(y_arr, y_pred, pos_label=0, zero_division=0)),
        "good_recall": float(recall_score(y_arr, y_pred, pos_label=0, zero_division=0)),
        "good_f1": float(f1_score(y_arr, y_pred, pos_label=0, zero_division=0)),
    }
