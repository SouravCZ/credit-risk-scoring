"""Leakage-safe feature preprocessing for the South German Credit dataset.

Builds a single scikit-learn ``ColumnTransformer`` that handles imputation,
log1p transform, standardisation, and one-hot encoding (with rare-category
folding) so that all statistics are fit *only* on training folds inside a
``Pipeline``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .data_prep import DEFAULT_RAW_PATH, load_raw_data, prepare_dataframe

TARGET_COLUMN = "credit_risk"
POSITIVE_CLASS = 1  # bad = default
NEGATIVE_CLASS = 0  # good

RARE_THRESHOLD = 0.02  # categories below 2% of training rows fold into infrequent
TEST_SIZE = 0.20
RANDOM_STATE = 42

ROOT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT_DIR / "models"

ORDINAL_COLUMNS: list[str] = [
    "status",
    "credit_history",
    "savings",
    "employment_duration",
    "installment_rate",
    "present_residence",
    "property",
    "other_installment_plans",
    "number_credits",
    "job",
    "people_liable",
]

# Protected / sensitive attributes excluded from model inputs:
# - personal_status_sex (sex / marital status)
# - foreign_worker (nationality / immigration status)
# - age (protected class under fair-lending rules; correlated with employment_duration)
EXCLUDED_PROTECTED_COLUMNS: list[str] = [
    "personal_status_sex",
    "foreign_worker",
    "age",
]

NOMINAL_COLUMNS: list[str] = [
    "purpose",
    "housing",
    "other_debtors",
    "telephone",
]

LOG_TRANSFORM_COLUMNS: list[str] = ["duration", "amount"]
NUMERIC_COLUMNS: list[str] = LOG_TRANSFORM_COLUMNS
RAW_FEATURE_COLUMNS: list[str] = ORDINAL_COLUMNS + NUMERIC_COLUMNS + NOMINAL_COLUMNS


def build_preprocessor(rare_threshold: float = RARE_THRESHOLD) -> ColumnTransformer:
    """Return an unfitted ``ColumnTransformer`` for raw South German Credit rows.

    All imputers, scalers, and category frequencies are learned strictly during
    ``fit`` on the training fold.
    """
    ordinal_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )

    log_numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scaler", StandardScaler()),
        ]
    )

    nominal_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    min_frequency=rare_threshold,
                    handle_unknown="infrequent_if_exist",
                    drop="if_binary",
                    sparse_output=False,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("ordinal", ordinal_pipe, ORDINAL_COLUMNS),
            ("log_numeric", log_numeric_pipe, LOG_TRANSFORM_COLUMNS),
            ("nominal", nominal_pipe, NOMINAL_COLUMNS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    preprocessor.set_output(transform="pandas")
    return preprocessor


def build_target(df: pd.DataFrame) -> pd.Series:
    """Map ``credit_risk`` labels to binary integers (1 = bad, 0 = good)."""
    return df[TARGET_COLUMN].map({"good": NEGATIVE_CLASS, "bad": POSITIVE_CLASS}).astype(int)


def stratified_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified train/test split preserving class balance."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )


def load_and_split(
    raw_path: Path | str = DEFAULT_RAW_PATH,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load validated raw data and return stratified raw train/test splits."""
    df = prepare_dataframe(load_raw_data(raw_path))
    X_raw = df[RAW_FEATURE_COLUMNS].copy()
    y = build_target(df)
    return stratified_split(X_raw, y, test_size=test_size, random_state=random_state)


def main() -> None:
    """Verify the split and show the unfitted pipeline structure."""
    X_train_raw, X_test_raw, y_train, y_test = load_and_split()
    pre = build_preprocessor()
    X_train_t = pre.fit_transform(X_train_raw)
    print(
        f"Split: train={len(X_train_raw)} (bad {y_train.mean() * 100:.1f}%), "
        f"test={len(X_test_raw)} (bad {y_test.mean() * 100:.1f}%)"
    )
    print(f"Transformed train shape: {X_train_t.shape}")
    print(f"Columns ({len(X_train_t.columns)}): {list(X_train_t.columns)}")


if __name__ == "__main__":
    main()
