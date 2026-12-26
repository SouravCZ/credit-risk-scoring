"""Tests for leakage-safe preprocessing and stratified splitting."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features import (
    NUMERIC_COLUMNS,
    ORDINAL_COLUMNS,
    RAW_FEATURE_COLUMNS,
    build_preprocessor,
    load_and_split,
)


def test_stratified_split_sizes_and_disjoint() -> None:
    X_train, X_test, y_train, y_test = load_and_split()
    assert len(X_train) == 800
    assert len(X_test) == 200
    assert set(X_train.index).isdisjoint(set(X_test.index))
    assert list(X_train.columns) == RAW_FEATURE_COLUMNS
    assert abs(y_train.mean() - 0.30) < 1e-6
    assert abs(y_test.mean() - 0.30) < 1e-6


def test_preprocessor_expected_columns_and_no_nans() -> None:
    X_train, X_test, _, _ = load_and_split()
    pre = build_preprocessor()
    X_tr_t = pre.fit_transform(X_train)
    X_te_t = pre.transform(X_test)

    assert isinstance(X_tr_t, pd.DataFrame)
    assert list(X_tr_t.columns) == list(X_te_t.columns)
    for col in ORDINAL_COLUMNS + NUMERIC_COLUMNS:
        assert col in X_tr_t.columns
    assert not X_tr_t.isna().any().any()
    assert not X_te_t.isna().any().any()


def test_preprocessor_no_leakage_from_test_fold() -> None:
    X_train, X_test, _, _ = load_and_split()
    pre = build_preprocessor()
    pre.fit(X_train)

    # Verify age scaler learned statistics strictly from X_train, not full dataset
    age_scaler = pre.named_transformers_["age_numeric"].named_steps["scaler"]
    assert np.isclose(age_scaler.mean_[0], X_train["age"].mean())
    full_age_mean = pd.concat([X_train, X_test])["age"].mean()
    assert not np.isclose(age_scaler.mean_[0], full_age_mean)

    # Unseen category and extreme test value must transform cleanly without refitting
    X_perturbed = X_test.copy()
    X_perturbed.iloc[0, X_perturbed.columns.get_loc("purpose")] = 99
    X_perturbed.iloc[0, X_perturbed.columns.get_loc("age")] = np.nan
    out = pre.transform(X_perturbed)
    assert not out.isna().any().any()
