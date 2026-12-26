"""Calibration comparison on CV and one-time evaluation on the held-out test set."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import yaml
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .evaluate import (
    bootstrap_test_metrics,
    compute_probability_metrics,
    compute_threshold_metrics,
)
from .features import RANDOM_STATE, build_preprocessor, load_and_split
from .threshold import (
    COST_PLOT_PATH,
    THRESHOLD_METRICS_PATH,
    expected_cost_per_applicant,
    plot_cost_curves,
    sweep_thresholds,
    trivial_policy_costs,
)
from .train import evaluate_cv

ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT_DIR / "config.yaml"
MODELS_DIR = ROOT_DIR / "models"
FINAL_PIPELINE_PATH = MODELS_DIR / "final_pipeline.joblib"
TEST_METRICS_PATH = MODELS_DIR / "test_metrics.json"


def _make_lr_pipeline(calibration: str, imbalance_strategy: str = "none") -> Pipeline:
    cw = "balanced" if imbalance_strategy == "class_weight" else None
    base_lr = LogisticRegression(
        max_iter=1000,
        class_weight=cw,
        random_state=RANDOM_STATE,
    )
    if calibration == "uncalibrated":
        clf: Any = base_lr
    elif calibration in {"sigmoid", "isotonic"}:
        inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
        clf = CalibratedClassifierCV(estimator=base_lr, method=calibration, cv=inner_cv)
    else:
        raise ValueError(f"Unknown calibration method: {calibration}")

    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            ("scaler", StandardScaler()),
            ("clf", clf),
        ]
    )


def main() -> None:
    """Compare calibration via CV Brier, fit final pipeline, and evaluate once on test."""
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    imbalance_strategy = str(cfg["model"]["imbalance_strategy"])
    fp_cost = float(cfg["cost_matrix"]["fp_cost"])
    fn_cost = float(cfg["cost_matrix"]["fn_cost"])
    primary_ratio = fn_cost / fp_cost
    ratios = [float(r) for r in cfg["cost_matrix"]["sensitivity_ratios"]]
    if primary_ratio not in ratios:
        ratios.append(primary_ratio)

    X_train_raw, X_test_raw, y_train, y_test = load_and_split()

    cal_methods = ["uncalibrated", "sigmoid", "isotonic"]
    cal_results: dict[str, Any] = {}
    oof_by_method: dict[str, np.ndarray] = {}

    print("Calibration comparison (5-fold CV Brier score):")
    for method in cal_methods:
        res = evaluate_cv(
            lambda m=method: _make_lr_pipeline(m, imbalance_strategy),
            X_train_raw,
            y_train,
            n_splits=5,
        )
        cal_results[method] = res["summary"]
        oof_by_method[method] = np.asarray(res["oof_proba"], dtype=float)
        b = res["summary"]["brier"]
        print(
            f"  {method:<14} Brier={b['mean']:.4f}±{b['std']:.4f}  "
            f"ROC-AUC={res['summary']['roc_auc']['mean']:.4f}"
        )

    uncal_brier = cal_results["uncalibrated"]["brier"]["mean"]
    uncal_std = cal_results["uncalibrated"]["brier"]["std"]
    best_cal = min(["sigmoid", "isotonic"], key=lambda m: cal_results[m]["brier"]["mean"])
    best_cal_brier = cal_results[best_cal]["brier"]["mean"]

    # Keep calibrator only if it improves Brier beyond fold-to-fold std / noise
    # (or meaningful improvement; here we check both improvement > 0 and > 0.5 * std).
    improvement = uncal_brier - best_cal_brier
    if improvement > 0.5 * uncal_std:
        chosen_cal = best_cal
        cal_note = (
            f"Kept '{best_cal}' calibration: CV Brier improved from "
            f"{uncal_brier:.4f}±{uncal_std:.4f} to {best_cal_brier:.4f} "
            f"(improvement {improvement:.4f} > 0.5*std {0.5 * uncal_std:.4f})."
        )
    else:
        chosen_cal = "uncalibrated"
        cal_note = (
            f"Kept 'uncalibrated': best calibrator '{best_cal}' Brier {best_cal_brier:.4f} "
            f"did not beat uncalibrated {uncal_brier:.4f}±{uncal_std:.4f} beyond noise."
        )
    print(f"\nCalibration decision: {cal_note}")

    # Recompute cost-based threshold on the chosen pipeline's CV OOF probabilities
    # so the threshold matches the shipped probability scale.
    sweep = sweep_thresholds(
        y_train.to_numpy(),
        oof_by_method[chosen_cal],
        ratios=ratios,
        fp_cost=fp_cost,
        uncalibrated_proba=oof_by_method["uncalibrated"],
    )
    primary_key = f"{primary_ratio:g}:1"
    plot_cost_curves(sweep, COST_PLOT_PATH, primary_ratio=primary_key)
    chosen_threshold = round(sweep["curves"][primary_key]["best_threshold"], 4)

    threshold_out = {
        "model": cfg["model"]["name"],
        "imbalance_strategy": cfg["model"]["imbalance_strategy"],
        "calibration": "none" if chosen_cal == "uncalibrated" else chosen_cal,
        "primary_cost_ratio": primary_key,
        "chosen_threshold": chosen_threshold,
        "ratios": {
            label: {k: v for k, v in curve.items() if k != "costs"}
            for label, curve in sweep["curves"].items()
        },
        "plot_path": str(COST_PLOT_PATH.relative_to(ROOT_DIR)).replace("\\", "/"),
    }
    THRESHOLD_METRICS_PATH.write_text(json.dumps(threshold_out, indent=2), encoding="utf-8")

    cfg["model"]["calibration"] = "none" if chosen_cal == "uncalibrated" else chosen_cal
    cfg["decision_threshold"] = chosen_threshold
    CONFIG_PATH.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    # Fit final pipeline on full 80% training set and persist
    final_pipeline = _make_lr_pipeline(chosen_cal, imbalance_strategy)
    final_pipeline.fit(X_train_raw, y_train)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipeline, FINAL_PIPELINE_PATH)

    # Also fit uncalibrated pipeline on 80% train for the naive 1/(1+cost_ratio) baseline
    uncal_pipeline = _make_lr_pipeline("uncalibrated", imbalance_strategy)
    uncal_pipeline.fit(X_train_raw, y_train)
    y_test_uncal_proba = uncal_pipeline.predict_proba(X_test_raw)[:, 1]
    naive_threshold = 1.0 / (1.0 + primary_ratio)

    # ONE-TIME evaluation on held-out 20% test set
    y_test_proba = final_pipeline.predict_proba(X_test_raw)[:, 1]
    y_test_arr = y_test.to_numpy()
    prob_metrics = compute_probability_metrics(y_test_arr, y_test_proba)
    thresh_metrics = compute_threshold_metrics(y_test_arr, y_test_proba, threshold=chosen_threshold)
    test_expected_cost = expected_cost_per_applicant(
        y_test_arr, y_test_proba, threshold=chosen_threshold, fn_cost=fn_cost, fp_cost=fp_cost
    )
    test_cost_at_050 = expected_cost_per_applicant(
        y_test_arr, y_test_proba, threshold=0.50, fn_cost=fn_cost, fp_cost=fp_cost
    )
    test_naive_cost = expected_cost_per_applicant(
        y_test_arr, y_test_uncal_proba, threshold=naive_threshold, fn_cost=fn_cost, fp_cost=fp_cost
    )
    test_trivial = trivial_policy_costs(y_test_arr, fn_cost=fn_cost, fp_cost=fp_cost)
    cm = thresh_metrics["confusion_matrix"]
    good_rejected_share = float(cm["fp"] / (cm["tn"] + cm["fp"]))
    test_cis = bootstrap_test_metrics(
        y_test_arr,
        y_test_proba,
        threshold=chosen_threshold,
        fn_cost=fn_cost,
        fp_cost=fp_cost,
        n_resamples=1000,
        random_state=RANDOM_STATE,
    )

    test_report = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "model": cfg["model"]["name"],
        "imbalance_strategy": cfg["model"]["imbalance_strategy"],
        "calibration_comparison_cv": {m: cal_results[m] for m in cal_methods},
        "chosen_calibration": chosen_cal,
        "calibration_note": cal_note,
        "chosen_threshold": chosen_threshold,
        "cost_matrix": {"fp_cost": fp_cost, "fn_cost": fn_cost, "ratio": primary_key},
        "n_test": int(len(y_test_arr)),
        "positive_rate_test": float(y_test_arr.mean()),
        "probability_metrics": prob_metrics,
        "threshold_metrics": thresh_metrics,
        "test_bootstrap_95_ci": test_cis,
        "cv_vs_test": {
            k: {
                "cv_mean": cal_results[chosen_cal][k]["mean"],
                "cv_std": cal_results[chosen_cal][k]["std"],
                "test_point": test_cis[k]["point"],
                "test_ci_95": [test_cis[k]["ci_95_low"], test_cis[k]["ci_95_high"]],
            }
            for k in ["roc_auc", "pr_auc", "brier", "ks", "recall_at_p50"]
        },
        "good_rejected_share": good_rejected_share,
        "expected_cost_at_chosen_threshold": test_expected_cost,
        "expected_cost_at_0_50": test_cost_at_050,
        "cost_baselines": {
            "approve_all": test_trivial["approve_all"],
            "reject_all": test_trivial["reject_all"],
            "best_trivial": test_trivial["best_trivial"],
            "naive_uncalibrated_threshold": float(naive_threshold),
            "naive_uncalibrated_cost": test_naive_cost,
            "improvement_over_best_trivial": float(
                test_trivial["best_trivial"] - test_expected_cost
            ),
        },
    }
    TEST_METRICS_PATH.write_text(json.dumps(test_report, indent=2), encoding="utf-8")

    print("\n=== HELD-OUT TEST SET EVALUATION (n=200) ===")
    print(f"  Threshold: {chosen_threshold} (cost ratio {primary_key})")
    for k, v in prob_metrics.items():
        print(f"  {k:<18} {v:.4f}")
    cm = thresh_metrics["confusion_matrix"]
    print(f"  Confusion matrix:  TN={cm['tn']}  FP={cm['fp']}  FN={cm['fn']}  TP={cm['tp']}")
    print(
        f"  Bad  (1): precision={thresh_metrics['bad_precision']:.4f}, "
        f"recall={thresh_metrics['bad_recall']:.4f}, f1={thresh_metrics['bad_f1']:.4f}"
    )
    print(
        f"  Good (0): precision={thresh_metrics['good_precision']:.4f}, "
        f"recall={thresh_metrics['good_recall']:.4f}, f1={thresh_metrics['good_f1']:.4f}"
    )
    print(
        f"  Expected cost/applicant: {test_expected_cost:.4f} (vs {test_cost_at_050:.4f} @ t=0.50)"
    )
    print(f"\nSaved final pipeline -> {FINAL_PIPELINE_PATH}")
    print(f"Saved test metrics   -> {TEST_METRICS_PATH}")


if __name__ == "__main__":
    main()
