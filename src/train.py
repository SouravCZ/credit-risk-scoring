"""Baseline model training (Stage 3).

Trains a **plain** logistic regression with sklearn defaults (solver lbfgs,
L2 penalty, C=1.0, no class weighting, no resampling). With a 30% positive
class the imbalance is mild, so the baseline deliberately does not reach for
SMOTE / class_weight: if those prove necessary, the Stage 4 comparison will
show it.

Inputs are the engineered matrices written by ``src.features.run_pipeline()``
into ``data/processed/`` (X_train, X_test, y_train, y_test). The fitted model
and its evaluation metrics are saved to ``models/``.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .evaluate import evaluate_classifier

ROOT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"

MODEL_ARTIFACT = MODELS_DIR / "logistic_baseline.joblib"
METRICS_ARTIFACT = MODELS_DIR / "logistic_baseline_metrics.json"

RANDOM_STATE = 42


def load_features(
    base_dir: Path | str = PROCESSED_DIR,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Load the engineered matrices; fail loudly if Stage 2 hasn't run."""
    base_dir = Path(base_dir)
    required = ["X_train.csv", "X_test.csv", "y_train.csv", "y_test.csv"]
    missing = [f for f in required if not (base_dir / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing processed files: {missing}. Run `python -m src.features` first."
        )

    X_train = pd.read_csv(base_dir / "X_train.csv")
    X_test = pd.read_csv(base_dir / "X_test.csv")
    y_train = pd.read_csv(base_dir / "y_train.csv").squeeze("columns")
    y_test = pd.read_csv(base_dir / "y_test.csv").squeeze("columns")
    return X_train, y_train, X_test, y_test


def train_baseline(X_train: pd.DataFrame, y_train: pd.Series) -> LogisticRegression:
    """Fit the plain logistic regression baseline."""
    return LogisticRegression(max_iter=1000, random_state=RANDOM_STATE).fit(
        X_train, y_train
    )


def main() -> None:
    """Train, evaluate (train + held-out test) and persist the baseline."""
    X_train, y_train, X_test, y_test = load_features()

    model = train_baseline(X_train, y_train)
    print(f"Trained LogisticRegression baseline ({model.get_params()['C']=}, "
          f"penalty={model.get_params()['penalty']}, no class_weight)")
    print(f"  Train: {X_train.shape[0]} rows, Test: {X_test.shape[0]} rows, "
          f"Features: {X_train.shape[1]}")

    result_train = evaluate_classifier(model, X_train, y_train, name="train")
    result_test = evaluate_classifier(model, X_test, y_test, name="test")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_ARTIFACT)
    print(f"\nSaved model -> {MODEL_ARTIFACT.name}")

    report = {
        "model": "logistic_regression",
        "hyperparameters": {k: v for k, v in model.get_params().items()},
        "feature_count": X_train.shape[1],
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "train": result_train.to_dict(),
        "test": result_test.to_dict(),
    }
    METRICS_ARTIFACT.write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(f"Saved metrics -> {METRICS_ARTIFACT.name}")


if __name__ == "__main__":
    main()