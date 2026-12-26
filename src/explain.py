"""SHAP global summary and local explanations for the shipped pipeline.

Important caveats
-----------------
* **Correlated features**: Features such as ``duration`` and ``amount`` (or
  ``status`` and ``savings``) are correlated; marginal/linear SHAP splits
  attribution across correlated predictors rather than isolating independent
  effects.
* **SHAP is not causal**: SHAP values explain the model's log-odds output
  given the observed training distribution; they do not measure the causal
  effect of intervening on an applicant's attributes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import yaml

from .features import load_and_split

ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT_DIR / "config.yaml"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports" / "shap"

FINAL_PIPELINE_PATH = MODELS_DIR / "final_pipeline.joblib"
EXPLAINER_ARTIFACT = MODELS_DIR / "shap_explainer.joblib"


def _transform_to_model_input(pipeline: Any, X_raw: pd.DataFrame) -> pd.DataFrame:
    """Apply ``preprocess`` and ``scaler`` steps to raw input features."""
    X_pre = pipeline.named_steps["preprocess"].transform(X_raw)
    if "scaler" in pipeline.named_steps:
        scaled = pipeline.named_steps["scaler"].transform(X_pre)
        return pd.DataFrame(scaled, columns=X_pre.columns, index=X_pre.index)
    return X_pre


def build_explainer(pipeline: Any, X_train_raw: pd.DataFrame) -> dict[str, Any]:
    """Build a LinearExplainer payload from the fitted pipeline and training data."""
    X_train_scaled = _transform_to_model_input(pipeline, X_train_raw)
    clf = pipeline.named_steps["clf"]

    if hasattr(clf, "calibrated_classifiers_"):
        coefs = np.mean([cc.estimator.coef_ for cc in clf.calibrated_classifiers_], axis=0)
        intercepts = np.mean(
            [cc.estimator.intercept_ for cc in clf.calibrated_classifiers_], axis=0
        )
    else:
        coefs = clf.coef_
        intercepts = clf.intercept_

    background_mean = X_train_scaled.mean(axis=0).to_numpy(dtype=float)
    return {
        "feature_names": list(X_train_scaled.columns),
        "coef": np.asarray(coefs, dtype=float).ravel(),
        "intercept": float(np.asarray(intercepts, dtype=float).ravel()[0]),
        "background_mean": background_mean,
    }


def explain_local(
    pipeline: Any,
    explainer_state: dict[str, Any],
    X_raw_row: pd.DataFrame,
    top_n: int | None = None,
) -> dict[str, Any]:
    """Compute exact linear SHAP contributions (log-odds) for one raw row.

    Note: SHAP values reflect associative model attributions, not causal
    effects, and correlated features share attribution.
    """
    X_scaled = _transform_to_model_input(pipeline, X_raw_row)
    x_vec = X_scaled.iloc[0].to_numpy(dtype=float)
    coef = explainer_state["coef"]
    bg_mean = explainer_state["background_mean"]
    intercept = explainer_state["intercept"]

    # Exact interventional LinearSHAP for linear models: phi_i = w_i * (x_i - E[x_i])
    shap_vals = coef * (x_vec - bg_mean)
    base_value = float(intercept + np.dot(coef, bg_mean))

    contributions = [
        {"feature": feat, "shap_value": float(val)}
        for feat, val in zip(explainer_state["feature_names"], shap_vals)
    ]
    contributions.sort(key=lambda c: abs(c["shap_value"]), reverse=True)
    if top_n is not None:
        contributions = contributions[:top_n]

    return {
        "base_value": base_value,
        "contributions": contributions,
        "note": "Log-odds SHAP attributions (non-causal; correlated features share attribution).",
    }


def compute_shap_matrix(
    explainer_state: dict[str, Any], X_scaled: pd.DataFrame
) -> shap.Explanation:
    """Compute a ``shap.Explanation`` matrix for global summary plots."""
    coef = explainer_state["coef"]
    bg_mean = explainer_state["background_mean"]
    intercept = explainer_state["intercept"]
    base_val = float(intercept + np.dot(coef, bg_mean))

    values = (X_scaled.to_numpy(dtype=float) - bg_mean) * coef
    return shap.Explanation(
        values=values,
        base_values=np.full(len(X_scaled), base_val),
        data=X_scaled.to_numpy(dtype=float),
        feature_names=explainer_state["feature_names"],
    )


def save_global_plots(explanation: shap.Explanation, X_scaled: pd.DataFrame) -> dict[str, float]:
    """Save SHAP beeswarm and mean-|SHAP| bar plots plus CSV."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    mean_abs = np.abs(explanation.values).mean(axis=0)
    importance = pd.Series(mean_abs, index=X_scaled.columns).sort_values(ascending=False)

    fig = plt.figure(figsize=(8, 6))
    shap.summary_plot(explanation.values, X_scaled, show=False, max_display=20)
    plt.title("SHAP summary (training set, linear log-odds; non-causal)")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "shap_summary_beeswarm.png", bbox_inches="tight", dpi=150)
    plt.close(fig)

    fig = plt.figure(figsize=(8, 6))
    shap.plots.bar(explanation, max_display=20, show=False)
    plt.title("Mean |SHAP| per feature (non-causal)")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "shap_mean_abs_bar.png", bbox_inches="tight", dpi=150)
    plt.close(fig)

    importance.to_csv(REPORTS_DIR / "mean_abs_shap.csv")
    return importance.to_dict()


def save_waterfall(
    explanation: shap.Explanation,
    y_true: pd.Series,
    proba: np.ndarray,
    threshold: float,
    idx: int,
    out_name: str,
) -> None:
    """Save a local SHAP waterfall plot for example ``idx``."""
    pred = int(proba[idx] >= threshold)
    truth = int(y_true.iloc[idx])

    fig = plt.figure(figsize=(10, 6))
    shap.plots.waterfall(explanation[idx], max_display=15, show=False)
    plt.title(
        f"{out_name} | row {idx} | true={'bad' if truth else 'good'} "
        f"pred={'bad' if pred else 'good'} | P(bad)={proba[idx]:.3f}"
    )
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / f"waterfall_{out_name}.png", bbox_inches="tight", dpi=150)
    plt.close(fig)


def main() -> None:
    """Fit SHAP explainer on training data, save plots, and persist explainer state."""
    pipeline = joblib.load(FINAL_PIPELINE_PATH)
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    threshold = float(cfg["decision_threshold"])

    X_train_raw, X_test_raw, y_train, y_test = load_and_split()
    explainer_state = build_explainer(pipeline, X_train_raw)
    joblib.dump(explainer_state, EXPLAINER_ARTIFACT)

    X_train_scaled = _transform_to_model_input(pipeline, X_train_raw)
    train_explanation = compute_shap_matrix(explainer_state, X_train_scaled)
    importance = save_global_plots(train_explanation, X_train_scaled)

    # Local waterfall examples on test rows using training-fit explainer
    X_test_scaled = _transform_to_model_input(pipeline, X_test_raw)
    test_explanation = compute_shap_matrix(explainer_state, X_test_scaled)
    proba_test = pipeline.predict_proba(X_test_raw)[:, 1]
    y_np = y_test.to_numpy()
    pred_test = (proba_test >= threshold).astype(int)

    tp_idx = np.where((pred_test == 1) & (y_np == 1))[0]
    tp_choice = int(tp_idx[np.argmax(proba_test[tp_idx])]) if len(tp_idx) else 0
    fn_idx = np.where((pred_test == 0) & (y_np == 1))[0]
    fn_choice = int(fn_idx[np.argmax(proba_test[fn_idx])]) if len(fn_idx) else 0

    save_waterfall(test_explanation, y_test, proba_test, threshold, tp_choice, "correct")
    save_waterfall(test_explanation, y_test, proba_test, threshold, fn_choice, "misclassified")

    print("SHAP global top-10 features (mean |SHAP| in log-odds):")
    for feat, val in list(importance.items())[:10]:
        print(f"  {feat:<28} {val:.4f}")
    print(
        "\nCaveats: correlated features (e.g. duration/amount) share attribution; "
        "SHAP is not causal."
    )
    print(f"Saved explainer -> {EXPLAINER_ARTIFACT}")
    print(f"Saved plots     -> {REPORTS_DIR}")


if __name__ == "__main__":
    main()
