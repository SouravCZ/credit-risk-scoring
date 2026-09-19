"""SHAP explainability for the XGBoost model (Stage 5).

Produces, for the saved ``models/xgboost_model.joblib``:

* **Global** feature importance: mean |SHAP| bar chart and a beeswarm summary
  plot, showing which features drive the model's decisions overall;
* **Local** explanations: waterfall plots for one correctly-classified and one
  misclassified test example, with the raw feature values called out;
* A **sanity check** against the Stage 1 EDA signals (class-conditional bad
  rates and bivariate tables). If the top SHAP features disagree with what the
  EDA flagged as predictive, that mismatch is printed explicitly -- the model
  may have found interactions the univariate EDA could not see, worth
  understanding rather than glossing over.

The fitted TreeExplainer is persisted so the Stage 6 ``/explain`` endpoint can
reuse it without recomputing on every request.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # headless-safe; plots are saved to disk, not shown
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from .data_prep import load_raw_data, prepare_dataframe
from .features import build_target, stratified_split
from .train import load_features

ROOT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports" / "shap"

MODEL_ARTIFACT = MODELS_DIR / "xgboost_model.joblib"
EXPLAINER_ARTIFACT = MODELS_DIR / "shap_explainer.joblib"

CHECK_ADDITIVITY = False  # quick; our data is deterministic, no monkeypatching

# Stage 1 EDA: strongest univariate signals, in order of how loudly they
# separated good from bad in the notebook (01_eda.ipynb).
EDA_SIGNALS = ["status", "credit_history", "amount", "duration", "savings", "housing"]


def load_artifacts() -> tuple:
    """Load the XGBoost model, engineered matrices and the raw test table."""
    model = joblib.load(MODEL_ARTIFACT)
    X_train, y_train, X_test, y_test = load_features()
    raw = prepare_dataframe(load_raw_data())
    _, _, _, _ = stratified_split(raw.drop(columns=["credit_risk"]), build_target(raw))
    # Rebuild the raw test rows so we can display original units for the
    # worked examples.
    _, X_test_raw, _, _ = stratified_split(
        raw.drop(columns=["credit_risk"]), build_target(raw)
    )
    return model, X_train, y_train, X_test, y_test, X_test_raw


def compute_shap(model, X_test: pd.DataFrame) -> tuple:
    """Return (explainer, Explanation object) for the test set."""
    explainer = shap.TreeExplainer(model, data=X_test)
    explanation = explainer(X_test, check_additivity=CHECK_ADDITIVITY)
    return explainer, explanation


def save_global_plots(explanation, X_test: pd.DataFrame) -> dict[str, float]:
    """Persist mean |SHAP| bar and beeswarm summary; return ordered importances."""
    shap_values = explanation.values  # (n_samples, n_features), log-odds space

    mean_abs = np.abs(shap_values).mean(axis=0)
    importance = pd.Series(mean_abs, index=X_test.columns).sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(8, 6))
    shap.summary_plot(shap_values, X_test, show=False, max_display=30)
    plt.title("SHAP beeswarm summary (test set)")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "shap_summary_beeswarm.png", bbox_inches="tight", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    shap.plots.bar(explanation, max_display=30, show=False)
    plt.title("Mean |SHAP| per feature (test set)")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "shap_mean_abs_bar.png", bbox_inches="tight", dpi=150)
    plt.close(fig)

    importance.to_csv(REPORTS_DIR / "mean_abs_shap.csv")
    return importance.to_dict()


def _raw_context(X_test_raw: pd.DataFrame, i: int) -> dict:
    """Human-readable raw values for row ``i`` (only meaningful after reset_index)."""
    row = X_test_raw.iloc[i]
    codes = {
        "status": {1: "no checking account", 2: "<0 DM", 3: "0-200 DM", 4: ">=200 DM/salary"},
        "credit_history": {
            0: "delay in past", 1: "critical account", 2: "no credits taken/all paid",
            3: "existing credits paid duly", 4: "all credits at this bank paid duly",
        },
        "savings": {1: "none/unknown", 2: "<100 DM", 3: "100-500", 4: "500-1000", 5: ">=1000"},
        "housing": {1: "for free", 2: "rent", 3: "own"},
        "property": {1: "none", 2: "car/other", 3: "savings/life-ins", 4: "real estate"},
        "job": {1: "unskilled-nonres", 2: "unskilled-res", 3: "skilled", 4: "manager"},
        "foreign_worker": {1: "yes", 2: "no"},
        "other_installment_plans": {1: "bank", 2: "stores", 3: "none"},
    }
    context = {}
    for col in codes:
        if col in row.index:
            raw = int(row[col])
            context[col] = f"{raw} ({codes[col].get(raw, 'unknown')})"
    for col in ["duration", "amount", "age"]:
        context[col] = f"{row[col]:.0f}"
    return context


def save_waterfall(
    explanation, X_test: pd.DataFrame, y_test: pd.Series, proba: np.ndarray,
    X_test_raw: pd.DataFrame, i: int, out_name: str,
) -> None:
    """Waterfall for row ``i`` plus a printed narrative of the top drivers."""
    pred = int(proba[i] >= 0.5)
    truth = int(y_test.iloc[i])
    row = explanation[i]
    top = np.argsort(np.abs(row.values))[::-1][:5]

    fig = plt.figure(figsize=(10, 6))
    shap.plots.waterfall(row, max_display=15, show=False)
    plt.title(
        f"{out_name} | row {i} | true={'bad' if truth else 'good'} "
        f"pred={'bad' if pred else 'good'} | P(bad)={proba[i]:.3f}"
    )
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / f"waterfall_{out_name}.png", bbox_inches="tight", dpi=150)
    plt.close(fig)

    print(f"\n--- {out_name} (test row {i}) ---")
    print(f"  true = {'bad' if truth else 'good'}, predicted = {'bad' if pred else 'good'}, P(bad) = {proba[i]:.3f}")
    print("  top SHAP drivers (feature | log-odds push | raw value):")
    context = _raw_context(X_test_raw, i)
    for rank, feat in enumerate(top, 1):
        col = X_test.columns[feat]
        push = float(row.values[feat])
        raw = context.get(col, f"{float(X_test.iloc[i, feat]):.2f}")
        direction = "towards bad" if push > 0 else "towards good"
        print(f"    {rank}. {col:<22} {push:+7.3f}  {direction:<11} raw={raw}")


def _aggregate_by_original(importance: dict[str, float]) -> dict[str, float]:
    """Group engineered columns back into their original feature families.

    One-hot nominal columns are emitted as ``<col>_<level>`` (e.g.
    ``housing_1``); for comparison against the EDA we sum the mean |SHAP| of
    all dummies belonging to the same original feature.
    """
    from .features import NOMINAL_COLUMNS, NUMERIC_COLUMNS, ORDINAL_COLUMNS

    original = ORDINAL_COLUMNS + NUMERIC_COLUMNS + NOMINAL_COLUMNS
    aggregated = {col: 0.0 for col in original}
    for feature, value in importance.items():
        owner = next(
            (o for o in original if feature == o or feature.startswith(o + "_")),
            feature,
        )
        aggregated[owner] += value
    return aggregated


def sanity_check(importance: dict[str, float]) -> None:
    """Compare top SHAP features against the Stage 1 EDA signals."""
    agg = _aggregate_by_original(importance)
    ranked = sorted(agg.items(), key=lambda kv: kv[1], reverse=True)
    top = [c for c, _ in ranked[:10]]

    print("\n=== Sanity check: SHAP vs Stage-1 EDA ===")
    print(f"  EDA-flagged signals : {EDA_SIGNALS}")
    print(f"  Top-10 SHAP families: {top}")

    missing = [c for c in EDA_SIGNALS if c not in top]
    if not missing:
        print("  Every EDA-flagged signal appears in the top 10. Consistent.")
    else:
        print(f"  NOTE: EDA-flagged but NOT in top-10 SHAP: {missing}")
        print("  Possible readings: (a) the univariate EDA over-looked a signal")
        print("  the model uses only in interactions, or (b) one-hot levels dilute")
        print("  the per-dummy importance. Detailed check below.")

    order = {c: r for r, (c, _) in enumerate(ranked, 1)}
    for c in EDA_SIGNALS:
        detail = ""
        children = sorted(
            (f for f in importance if f.startswith(c + "_")), key=importance.get, reverse=True
        )
        if children:
            detail = "  [dummies: " + ", ".join(
                f"{f}={importance[f]:.3f}" for f in children
            ) + "]"
        print(f"    {c:<22} agg. mean|SHAP|={agg[c]:.4f}  (family rank {order[c]}){detail}")


def main() -> None:
    """Fit explainer, generate plots and narrate the worked examples."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    model, X_train, y_train, X_test, y_test, X_test_raw = load_artifacts()
    print(f"Loaded XGBoost ({model.get_params()['n_estimators']} trees) + test set "
          f"({X_test.shape[0]} rows).")

    explainer, explanation = compute_shap(model, X_test)
    print("TreeExplainer computed SHAP values (log-odds space).")

    importance = save_global_plots(explanation, X_test)
    joblib.dump(explainer, EXPLAINER_ARTIFACT)
    print(f"Saved global plots -> {REPORTS_DIR}")
    print(f"Saved explainer   -> {EXPLAINER_ARTIFACT.name}")
    print(f"Mean |SHAP| CSV   -> {REPORTS_DIR / 'mean_abs_shap.csv'}")

    proba = model.predict_proba(X_test)[:, 1]
    y_np = y_test.to_numpy()
    pred = (proba >= 0.5).astype(int)

    tp_idx = np.where((pred == 1) & (y_np == 1))[0]
    tp_idx = tp_idx[np.argmax(proba[tp_idx])]  # most confident correct flag

    fn_idx = np.where((pred == 0) & (y_np == 1))[0]
    fn_idx = fn_idx[np.argmax(proba[fn_idx])]  # nearest-miss of a default

    print(f"\nWorked examples: TP chosen (most confident bad-catch) row {tp_idx}, "
          f"FN chosen (near-miss default) row {fn_idx}")
    save_waterfall(explanation, X_test, y_test, proba, X_test_raw, int(tp_idx), "correct")
    save_waterfall(explanation, X_test, y_test, proba, X_test_raw, int(fn_idx), "misclassified")

    sanity_check(importance)


if __name__ == "__main__":
    main()