"""Data loading and validation for the raw credit dataset.

Responsibilities
----------------
* Read the raw South German Credit CSV from ``data/raw/``.
* Validate that the target column exists and contains only expected values.
* Remove exact duplicate rows (there are none in the current file, but the
  check is cheap insurance).
* Persist processed tables (e.g. engineered feature matrices) as CSV.

Keeping I/O in this module means feature engineering (``features.py``) can
assume it receives a validated DataFrame.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# Project layout: <repo>/src/data_prep.py -> <repo>/ is two levels up.
ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_RAW_PATH = ROOT_DIR / "data" / "raw" / "german_credit_data.csv"
DEFAULT_PROCESSED_DIR = ROOT_DIR / "data" / "processed"

# The corrected dataset codes the target as "good" / "bad".
TARGET_COLUMN = "credit_risk"
VALID_TARGET_VALUES = {"good", "bad"}


def load_raw_data(path: Path | str = DEFAULT_RAW_PATH) -> pd.DataFrame:
    """Read the raw CSV and run structural sanity checks on it.

    Raises:
        ValueError: if the target column is missing or contains unexpected
            values; FileNotFoundError if ``path`` cannot be read.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Raw data not found at {path}")

    df = pd.read_csv(path)

    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Missing target column {TARGET_COLUMN!r}; "
            f"got columns: {list(df.columns)}"
        )

    observed = set(df[TARGET_COLUMN].dropna().unique())
    unexpected = observed - VALID_TARGET_VALUES
    if unexpected:
        raise ValueError(
            f"Unexpected target values: {sorted(unexpected)}. "
            f"Expected one of {sorted(VALID_TARGET_VALUES)}."
        )

    return df


def drop_duplicate_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Return ``df`` with exact duplicate rows removed and index reset."""
    return df.drop_duplicates().reset_index(drop=True)


def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Run the basic cleaning steps and return a ready-to-use DataFrame.

    Currently only removes exact duplicate rows. Additional cleaning steps
    (imputation, column surgery, ...) would be added here.
    """
    return drop_duplicate_rows(df)


def save_processed(
    frame: pd.DataFrame,
    name: str,
    directory: Path | str = DEFAULT_PROCESSED_DIR,
) -> Path:
    """Persist ``frame`` as ``<name>.csv`` under ``directory``.

    Returns the path of the written file.
    """
    out_dir = Path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{name}.csv"
    frame.to_csv(out_path, index=False)
    return out_path


def main() -> None:
    """CLI entry point: load, validate and report on the raw data."""
    df = load_raw_data()
    df = prepare_dataframe(df)
    print(f"Loaded: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Duplicates removed: {df.duplicated().sum():,}")
    print(f"Target column: {TARGET_COLUMN!r}")
    print(df[TARGET_COLUMN].value_counts().to_string())


if __name__ == "__main__":
    main()