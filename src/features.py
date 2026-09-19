"""Feature engineering for the South German Credit dataset.

Encoding strategy
-----------------
The raw file stores most features as small integer codes from an ordered
survey. Which encoding each column gets depends on whether the code order is
meaningful:

* **Ordinal** - the codebook order maps monotonically (or near-monotonically)
  onto an underlying quantity or quality. These are passed through as their
  integer codes, which encodes both the ordering and the relative spacing of
  levels.
* **Nominal** - values are labels with no inherent order. These are one-hot
  encoded with ``drop_first`` so the most frequent category is the implicit
  reference (avoids the dummy-variable trap for the linear baseline in
  ``Stage 3``). Rare categories (fewer than ``rare_threshold`` of rows) are
  folded into a single ``other`` bucket to avoid near-empty dummy columns.
* **Numeric** - right-skewed variables (``amount``, ``duration``) are
  log-transformed, then all numeric variables are standardised (z-score).
  Standardisation keeps the linear model in Stage 3 well-conditioned.

The preprocessor is ``fit`` on the *training partition only* (category
frequencies and scaler statistics must not use test information), then applied
to both partitions. A fitted instance is persisted to ``models/`` so the exact
same transform can be re-applied to a single row in the API (Stage 6).

Split
-----
80/20 train/test with stratification on the target. With 1,000 rows this keeps
800 rows for training while leaving ~200 (60 ``bad``) for evaluation; the
30% minority class is too important to leave to chance sampling.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

TARGET_COLUMN = "credit_risk"
POSITIVE_CLASS = 1  # bad = default, the event being modelled
NEGATIVE_CLASS = 0  # good

RARE_THRESHOLD = 0.02  # categories below 2% of rows are folded into "other"
TEST_SIZE = 0.20
RANDOM_STATE = 42

ROOT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT_DIR / "models"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
PREPROCESSOR_ARTIFACT = MODELS_DIR / "preprocessor.joblib"

# Ordinal: integer codes passed through unchanged (order validated vs. the
# SGC codebook in data/raw/uci_522/codetable.txt and the EDA class-conditional
# tables).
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

# Nominal: no inherent order, one-hot encoded.
# housing is nominal *despite* integer codes: rent (code 2) shows the *lowest*
# bad rate while own/for-free are higher, so code order is not a risk order.
NOMINAL_COLUMNS: list[str] = [
    "purpose",
    "housing",
    "personal_status_sex",
    "other_debtors",
    "telephone",
    "foreign_worker",
]

# Numeric features (continuous).
NUMERIC_COLUMNS: list[str] = ["duration", "amount", "age"]

# Right-skewed and strictly positive: log-transform before standardising.
LOG_TRANSFORM_COLUMNS: list[str] = ["duration", "amount"]

OTHER_BUCKET = "other"


@dataclass
class CreditFeaturePreprocessor:
    """Learn a data-driven encoding from training data and transform any frame.

    The transform is deterministic: ``fit`` records the nominal category split
    (including the "other" bucket) and the numeric scaler, ``transform`` only
    applies those mappings. Categories seen at transform time that were not
    present during fit are folded into "other".
    """

    ordinal_columns: list[str] = field(default_factory=lambda: list(ORDINAL_COLUMNS))
    nominal_columns: list[str] = field(default_factory=lambda: list(NOMINAL_COLUMNS))
    numeric_columns: list[str] = field(default_factory=lambda: list(NUMERIC_COLUMNS))
    log_transform_columns: list[str] = field(
        default_factory=lambda: list(LOG_TRANSFORM_COLUMNS)
    )
    rare_threshold: float = RARE_THRESHOLD

    _nominal_categories: dict[str, list[object]] = field(
        default_factory=dict, repr=False
    )
    _nominal_features: dict[str, list[str]] = field(default_factory=dict, repr=False)
    _scaler: StandardScaler | None = field(default=None, repr=False)
    _feature_names: list[str] | None = field(default=None, repr=False)
    _fitted: bool = field(default=False, init=False, repr=False)

    # ------------------------------------------------------------------ fit

    def fit(self, X: pd.DataFrame) -> "CreditFeaturePreprocessor":
        """Learn category groups and scaler statistics from training data."""
        self._validate_columns(X)

        for col in self.nominal_columns:
            frequencies = X[col].value_counts(normalize=True)
            common = frequencies[frequencies >= self.rare_threshold].index.tolist()
            folded = sorted(set(X[col].unique()) - set(common))
            self._nominal_categories[col] = common
            # dummy columns we will emit: the reference (most frequent)
            # category is dropped to avoid collinearity; an "other" dummy is
            # only created when at least one rare category was folded.
            self._nominal_features[col] = [
                f"{col}_{c}" for c in common[1:]
            ] + ([f"{col}_{OTHER_BUCKET}"] if folded else [])

        numeric = self._log_and_select(X[self.numeric_columns])
        self._scaler = StandardScaler().fit(numeric)

        self._feature_names = (
            list(self.ordinal_columns)
            + list(self.numeric_columns)
            + [f for col in self.nominal_columns for f in self._nominal_features[col]]
        )
        self._fitted = True
        return self

    # --------------------------------------------------------------- transform

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply the fitted encoding to ``X``, returning engineered features."""
        if not self._fitted:
            raise RuntimeError(
                "CreditFeaturePreprocessor.transform() called before fit()."
            )
        self._validate_columns(X)

        ordinal = X[self.ordinal_columns].astype(int)

        numeric = self._log_and_select(X[self.numeric_columns])
        numeric_scaled = pd.DataFrame(
            self._scaler.transform(numeric),  # type: ignore[union-attr]
            columns=self.numeric_columns,
            index=X.index,
        )

        nominal_parts: list[pd.DataFrame] = []
        for col in self.nominal_columns:
            grouped = X[col].where(
                X[col].isin(self._nominal_categories[col]), OTHER_BUCKET
            )
            dummies = pd.get_dummies(
                grouped, prefix=col, prefix_sep="_", dtype=int
            )
            # Align to the columns learned at fit time; missing columns are
            # filled with 0, which corresponds to the dropped reference level.
            expected = self._nominal_features[col]
            dummies = dummies.reindex(columns=expected, fill_value=0)
            nominal_parts.append(dummies)

        encoded = pd.concat(
            [ordinal, numeric_scaled, *nominal_parts], axis=1
        ).loc[:, self._feature_names]  # type: ignore[arg-type]

        return encoded

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Fit on ``X``, then return the transformed frame."""
        return self.fit(X).transform(X)

    # ------------------------------------------------------------------ misc

    def _log_and_select(self, frame: pd.DataFrame) -> pd.DataFrame:
        frame = frame.copy()
        for col in self.log_transform_columns:
            frame[col] = np.log1p(frame[col])
        return frame

    def _validate_columns(self, X: pd.DataFrame) -> None:
        expected = set(self.ordinal_columns + self.nominal_columns + self.numeric_columns)
        missing = sorted(expected - set(X.columns))
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

    @property
    def feature_names(self) -> list[str]:
        """Names of the engineered columns, in output order."""
        if not self._fitted:
            raise RuntimeError("feature_names() requires a fitted preprocessor.")
        return list(self._feature_names)  # type: ignore[arg-type]

    # ------------------------------------------------------------ persistence

    def get_state(self) -> dict:
        """Return a plain, serializable representation of the fitted state.

        Persisting a plain state dict (rather than the class instance) keeps
        the artifact decoupled from module/namespace context: ``python -m``
        executes modules as ``__main__``, which makes pickling the class
        instance fragile across processes. The only nested object is the
        sklearn ``StandardScaler``, which pickles normally.
        """
        return {
            "ordinal_columns": list(self.ordinal_columns),
            "nominal_columns": list(self.nominal_columns),
            "numeric_columns": list(self.numeric_columns),
            "log_transform_columns": list(self.log_transform_columns),
            "rare_threshold": float(self.rare_threshold),
            "nominal_categories": {
                k: list(v) for k, v in self._nominal_categories.items()
            },
            "nominal_features": {
                k: list(v) for k, v in self._nominal_features.items()
            },
            "scaler": self._scaler,
            "feature_names": list(self._feature_names) if self._fitted else None,
            "fitted": self._fitted,
        }

    @classmethod
    def from_state(cls, state: dict) -> "CreditFeaturePreprocessor":
        """Reconstruct a fitted preprocessor from ``get_state()`` output."""
        preprocessor = cls(
            ordinal_columns=state["ordinal_columns"],
            nominal_columns=state["nominal_columns"],
            numeric_columns=state["numeric_columns"],
            log_transform_columns=state["log_transform_columns"],
            rare_threshold=state["rare_threshold"],
        )
        preprocessor._nominal_categories = state["nominal_categories"]
        preprocessor._nominal_features = state["nominal_features"]
        preprocessor._scaler = state["scaler"]
        preprocessor._feature_names = state["feature_names"]
        preprocessor._fitted = state["fitted"]
        return preprocessor


def restore_preprocessor(path: Path | str = PREPROCESSOR_ARTIFACT) -> CreditFeaturePreprocessor:
    """Load a persisted preprocessor state from ``path``."""
    return CreditFeaturePreprocessor.from_state(joblib.load(path))


# --------------------------------------------------------------------- target


def build_target(df: pd.DataFrame) -> pd.Series:
    """Map the ``credit_risk`` label to a binary Series (1 = bad, 0 = good)."""
    return df[TARGET_COLUMN].map({"good": NEGATIVE_CLASS, "bad": POSITIVE_CLASS}).astype(int)


def stratified_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified 80/20 split so both partitions keep the 70/30 class balance."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )


# --------------------------------------------------------------------- driver


def run_pipeline() -> dict:
    """End-to-end feature engineering: load, split, fit, transform, persist.

    Returns a summary dict with the partition sizes, class balance and the
    engineered feature names.
    """
    from .data_prep import load_raw_data, prepare_dataframe

    df = prepare_dataframe(load_raw_data())

    X_raw = df.drop(columns=[TARGET_COLUMN])
    y = build_target(df)

    # Fit the preprocessor on the *training* partition only.
    X_train_raw, X_test_raw, y_train, y_test = stratified_split(X_raw, y)

    preprocessor = CreditFeaturePreprocessor().fit(X_train_raw)
    X_train = preprocessor.transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(preprocessor.get_state(), PREPROCESSOR_ARTIFACT)
    X_train.to_csv(PROCESSED_DIR / "X_train.csv", index=False)
    X_test.to_csv(PROCESSED_DIR / "X_test.csv", index=False)
    y_train.to_csv(PROCESSED_DIR / "y_train.csv", index=False)
    y_test.to_csv(PROCESSED_DIR / "y_test.csv", index=False)

    return {
        "n_rows": len(df),
        "train_size": len(X_train),
        "test_size": len(X_test),
        "train_class_share_bad": round(y_train.mean() * 100, 2),
        "test_class_share_bad": round(y_test.mean() * 100, 2),
        "n_features": X_train.shape[1],
        "feature_names": X_train.columns.tolist(),
        "nominal_groups": {
            col: preprocessor._nominal_categories[col]
            for col in preprocessor.nominal_columns
        },
        "artifacts": {
            "preprocessor": str(PREPROCESSOR_ARTIFACT),
            "X_train": str(PROCESSED_DIR / "X_train.csv"),
            "X_test": str(PROCESSED_DIR / "X_test.csv"),
            "y_train": str(PROCESSED_DIR / "y_train.csv"),
            "y_test": str(PROCESSED_DIR / "y_test.csv"),
        },
    }


def main() -> None:
    """CLI entry point: run the pipeline and print a summary for review."""
    summary = run_pipeline()

    print(f"Rows: {summary['n_rows']:,}")
    print(
        "Split: "
        f"train={summary['train_size']:,} (bad {summary['train_class_share_bad']:.1f}%), "
        f"test={summary['test_size']:,} (bad {summary['test_class_share_bad']:.1f}%)"
    )
    print(f"Engineered features: {summary['n_features']}")
    print("\nNominal category groups (after rare-category folding):")
    for col, cats in summary["nominal_groups"].items():
        print(f"  {col:<20} -> {cats}")
    print("\nFeature columns (in order):")
    for i, name in enumerate(summary["feature_names"], 1):
        print(f"  {i:>3}. {name}")
    print(f"\nSaved artifacts: {summary['artifacts']}")


if __name__ == "__main__":
    main()