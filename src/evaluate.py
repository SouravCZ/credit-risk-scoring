"""Model evaluation metrics and report formatting.

The target is moderately imbalanced (30% bad credits), so accuracy on its own
is misleading: a naive "predict good" model would score 70%. Every evaluation
therefore reports:

* ROC-AUC and PR-AUC  -- threshold-free measures of ranking quality;
* precision, recall, F1 -- operating-point metrics at the decision threshold
  (default 0.5);
* accuracy and the confusion matrix -- for context and completeness.

``evaluate_classifier`` takes any fitted classifier with ``predict`` and
``predict_proba``, so the same code is reused for the baseline (Stage 3) and
the boosted model (Stage 4) for an honest comparison.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# The positive class is 1 == "bad" == default, from src.features.build_target.
POSITIVE_LABEL = 1

METRIC_ORDER = [
    "roc_auc",
    "pr_auc",
    "precision",
    "recall",
    "f1",
    "accuracy",
]


@dataclass
class EvaluationResult:
    """All metrics and the confusion matrix for one evaluation."""

    name: str
    metrics: dict[str, float]
    confusion: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "metrics": self.metrics,
            "confusion": self.confusion.tolist(),
        }


def _binary_confusion(
    y_true: np.ndarray, y_pred: np.ndarray
) -> tuple[int, int, int, int]:
    """Return (tn, fp, fn, tp) for a binary problem."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return int(tn), int(fp), int(fn), int(tp)


def evaluate_classifier(
    model: Any,
    X: pd.DataFrame,
    y_true: pd.Series | np.ndarray,
    name: str = "",
    threshold: float = 0.5,
) -> EvaluationResult:
    """Fit-time evaluation of ``model`` on ``(X, y_true)``.

    Args:
        model: fitted classifier exposing ``predict`` and ``predict_proba``.
        X: feature matrix in the model's expected column/order.
        y_true: binary labels (1 = bad, 0 = good).
        name: short label used in the printed report (e.g. "train"/"test").
        threshold: cutoff applied to the positive-class probability.

    Returns:
        EvaluationResult with metrics and the confusion matrix.
    """
    y_true = np.asarray(y_true)
    y_proba = model.predict_proba(X)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    metrics = {
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }
    tn, fp, fn, tp = _binary_confusion(y_true, y_pred)

    title = f"[{name}]" if name else ""
    print(f"\n{title} Evaluation (threshold={threshold:.2f})")
    print("-" * 46)
    for key in METRIC_ORDER:
        print(f"  {key:<10} {metrics[key]:.4f}")
    print("-" * 46)
    print(f"  confusion  TN={tn}  FP={fp}  FN={fn}  TP={tp}   (n={len(y_true)})")

    return EvaluationResult(name=name, metrics=metrics, confusion=np.array([[tn, fp], [fn, tp]]))


def optimal_threshold(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray,
) -> tuple[float, dict[str, float]]:
    """Find the decision threshold maximising F1 on ``(y_true, y_proba)``.

    Sweeps every distinct probability value and returns the threshold together
    with the F1 / precision / recall / accuracy achieved there. Useful to
    understand what recall is achievable if precision is sacrificed (e.g. a
    more aggressive screening policy), distinct from the default 0.5 point.
    """
    y_true = np.asarray(y_true)

    thresholds = np.unique(y_proba)
    best_score, best_metrics, best_threshold = -1.0, {}, 0.0
    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)
        score = f1_score(y_true, y_pred, zero_division=0)
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
            best_metrics = {
                "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                "f1": float(f1_score(y_true, y_pred, zero_division=0)),
                "accuracy": float(accuracy_score(y_true, y_pred)),
            }
    best_metrics["threshold"] = best_threshold
    return best_threshold, best_metrics