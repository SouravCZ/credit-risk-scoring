"""Improved model training (Stage 4): XGBoost.

Fits an XGBoost classifier with **light** hyperparameter tuning (a small grid
over ``learning_rate`` / ``max_depth`` / ``n_estimators`` using 5-fold
stratified cross-validation scored on ROC-AUC), then evaluates it with the
exact same ``evaluate_classifier`` used for the Stage 3 baseline so the two
models are directly comparable.

Two things are called out explicitly rather than buried in a table:

* recall on the bad-credit class at the default 0.5 threshold (baseline: 0.43);
* the train/test ROC-AUC gap (baseline: 0.837 train vs 0.748 test; a widening
  gap is a sign of overfitting, not improvement).

The final model is refit on the full training set and saved to ``models/``.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from xgboost import XGBClassifier

from .evaluate import evaluate_classifier, optimal_threshold
from .train import load_features

ROOT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT_DIR / "models"

MODEL_ARTIFACT = MODELS_DIR / "xgboost_model.joblib"
METRICS_ARTIFACT = MODELS_DIR / "xgboost_metrics.json"
BASELINE_METRICS_ARTIFACT = MODELS_DIR / "logistic_baseline_metrics.json"

RANDOM_STATE = 42

# Fixed base configuration for every fold/model.
BASE_PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "tree_method": "hist",
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

# Deliberately small grid -- 8 combinations, not a leaderboard hunt.
PARAM_GRID = {
    "learning_rate": [0.05, 0.1],
    "max_depth": [3, 5],
    "n_estimators": [200, 400],
}


def tune_xgboost(X_train: pd.DataFrame, y_train: pd.Series) -> dict:
    """Run the light grid search and return the best estimator + CV scores."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(
        XGBClassifier(**BASE_PARAMS),
        param_grid=PARAM_GRID,
        scoring="roc_auc",
        cv=cv,
        n_jobs=1,
        verbose=1,
    )
    search.fit(X_train, y_train)
    return {
        "best_estimator": search.best_estimator_,
        "best_params": search.best_params_,
        "best_cv_roc_auc": float(search.best_score_),
        "cv_results": search.cv_results_,
    }


def compare_against_baseline(boosted_train: dict, boosted_test: dict) -> None:
    """Print a metric-by-metric table vs. the Stage 3 logistic baseline."""
    if not BASELINE_METRICS_ARTIFACT.exists():
        print("\n(note: baseline metrics JSON not found - run `python -m src.train` first)")
        return
    baseline = json.loads(BASELINE_METRICS_ARTIFACT.read_text(encoding="utf-8"))
    base_m = baseline["test"]["metrics"]
    boost_m = boosted_test

    labels = {
        "roc_auc": "ROC-AUC",
        "pr_auc": "PR-AUC",
        "precision": "Precision",
        "recall": "Recall",
        "f1": "F1",
        "accuracy": "Accuracy",
    }
    print("\n=== Test-set comparison: logistic baseline vs XGBoost ===")
    print(f"  {'metric':<10} {'baseline':>10} {'xgboost':>10} {'delta':>8}")
    print("  " + "-" * 42)
    for key, label in labels.items():
        delta = boost_m[key] - base_m[key]
        marker = "  <--" if key == "recall" else ""
        print(f"  {label:<10} {base_m[key]:>10.4f} {boost_m[key]:>10.4f} {delta:>+8.4f}{marker}")
    gap_base = baseline["train"]["metrics"]["roc_auc"] - base_m["roc_auc"]
    gap_boost = boosted_train["roc_auc"] - boost_m["roc_auc"]
    print("\nTrain/test ROC-AUC gap (train minus test):")
    print(f"  baseline: {gap_base:.4f}   xgboost: {gap_boost:.4f}")


def main() -> None:
    """Tune, evaluate, compare and persist the XGBoost model."""
    X_train, y_train, X_test, y_test = load_features()

    print("Tuning XGBoost (grid: learning_rate x max_depth x n_estimators, 5-fold CV)...")
    tuned = tune_xgboost(X_train, y_train)
    model = tuned["best_estimator"]
    print(f"Best params: {tuned['best_params']}")
    print(f"Best CV ROC-AUC: {tuned['best_cv_roc_auc']:.4f}")

    result_train = evaluate_classifier(model, X_train, y_train, name="xgboost train")
    result_test = evaluate_classifier(model, X_test, y_test, name="xgboost test")

    assert result_test.name == "xgboost test"
    compare_against_baseline(result_train.metrics, result_test.metrics)

    # Operating-point note: what is achievable if we accept a lower threshold?
    y_proba_test = model.predict_proba(X_test)[:, 1]
    best_t, best_m = optimal_threshold(y_test.to_numpy(), y_proba_test)
    print(
        f"\nThreshold sweep: max-F1 operating point is {best_t:.3f} "
        f"-> precision {best_m['precision']:.3f}, recall {best_m['recall']:.3f}, "
        f"F1 {best_m['f1']:.3f} (vs default 0.50)"
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_ARTIFACT)

    report = {
        "model": "xgboost",
        "base_params": BASE_PARAMS,
        "best_params": tuned["best_params"],
        "best_cv_roc_auc": tuned["best_cv_roc_auc"],
        "feature_count": X_train.shape[1],
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "train": result_train.to_dict(),
        "test": result_test.to_dict(),
        "best_f1_operating_point": best_m,
    }
    METRICS_ARTIFACT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved model -> {MODEL_ARTIFACT.name}")
    print(f"Saved metrics -> {METRICS_ARTIFACT.name}")


if __name__ == "__main__":
    main()