"""Stratified 5-fold cross-validation comparison on the 80% training split.

The 20% held-out test set is never touched here. All preprocessing (imputation,
encoding, scaling) is fit strictly inside each CV training fold.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .evaluate import CV_METRIC_KEYS, compute_probability_metrics
from .features import RANDOM_STATE, build_preprocessor, load_and_split

ROOT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT_DIR / "models"
CV_METRICS_PATH = MODELS_DIR / "cv_metrics.json"

XGB_BASE_PARAMS: dict[str, Any] = {
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "tree_method": "hist",
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": RANDOM_STATE,
    "n_jobs": 1,
}

XGB_PARAM_GRID: dict[str, list[Any]] = {
    "clf__learning_rate": [0.05, 0.1],
    "clf__max_depth": [3, 5],
    "clf__n_estimators": [150, 300],
}


def _make_majority_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            ("clf", DummyClassifier(strategy="most_frequent")),
        ]
    )


def _make_logistic_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )


def _make_rf_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=8,
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                ),
            ),
        ]
    )


def _make_xgb_tuned_pipeline() -> GridSearchCV:
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    pipe = Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            ("clf", XGBClassifier(**XGB_BASE_PARAMS)),
        ]
    )
    return GridSearchCV(
        estimator=pipe,
        param_grid=XGB_PARAM_GRID,
        scoring="roc_auc",
        cv=inner_cv,
        n_jobs=1,
    )


def evaluate_cv(
    estimator_factory: Callable[[], Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = 5,
) -> dict[str, Any]:
    """Run stratified k-fold CV and return per-fold and mean/std summaries."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    fold_metrics: list[dict[str, float]] = []
    oof_proba = np.zeros(len(X_train), dtype=float)
    best_params_per_fold: list[dict[str, Any]] = []

    for train_idx, val_idx in cv.split(X_train, y_train):
        X_tr, y_tr = X_train.iloc[train_idx], y_train.iloc[train_idx]
        X_va, y_va = X_train.iloc[val_idx], y_train.iloc[val_idx]

        est = estimator_factory()
        est.fit(X_tr, y_tr)
        if hasattr(est, "best_params_"):
            best_params_per_fold.append(est.best_params_)
        proba = est.predict_proba(X_va)[:, 1]
        oof_proba[val_idx] = proba
        fold_metrics.append(compute_probability_metrics(y_va, proba))

    summary: dict[str, dict[str, float]] = {}
    for key in CV_METRIC_KEYS:
        vals = np.array([m[key] for m in fold_metrics], dtype=float)
        summary[key] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)),
        }

    result: dict[str, Any] = {
        "summary": summary,
        "folds": fold_metrics,
        "oof_proba": oof_proba.tolist(),
    }
    if best_params_per_fold:
        result["inner_best_params_per_fold"] = best_params_per_fold
    return result


def _make_imbalance_factory(
    model_name: str,
    strategy: str,
) -> Callable[[], Any]:
    """Build a pipeline factory for (model_name, imbalance_strategy).

    Never combines ``class_weight`` and ``SMOTE`` together.
    """
    if strategy not in {"none", "class_weight", "smote"}:
        raise ValueError(f"Unknown imbalance strategy: {strategy}")

    steps: list[tuple[str, Any]] = [("preprocess", build_preprocessor())]
    if model_name == "logistic_regression":
        steps.append(("scaler", StandardScaler()))
        if strategy == "smote":
            steps.append(("smote", SMOTE(random_state=RANDOM_STATE)))
        cw = "balanced" if strategy == "class_weight" else None
        steps.append(
            ("clf", LogisticRegression(max_iter=1000, class_weight=cw, random_state=RANDOM_STATE))
        )
        return lambda: ImbPipeline(steps=steps)

    if model_name == "random_forest":
        if strategy == "smote":
            steps.append(("smote", SMOTE(random_state=RANDOM_STATE)))
        cw = "balanced" if strategy == "class_weight" else None
        steps.append(
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=8,
                    class_weight=cw,
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                ),
            )
        )
        return lambda: ImbPipeline(steps=steps)

    if model_name == "xgboost":
        if strategy == "smote":
            steps.append(("smote", SMOTE(random_state=RANDOM_STATE)))
        xgb_params = dict(XGB_BASE_PARAMS)
        if strategy == "class_weight":
            # Stratified 70/30 training folds -> neg/pos = 700/300 = 7/3
            xgb_params["scale_pos_weight"] = 7.0 / 3.0
        steps.append(("clf", XGBClassifier(**xgb_params)))

        def _factory() -> GridSearchCV:
            inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
            return GridSearchCV(
                estimator=ImbPipeline(steps=steps),
                param_grid=XGB_PARAM_GRID,
                scoring="roc_auc",
                cv=inner_cv,
                n_jobs=1,
            )

        return _factory

    raise ValueError(f"Unsupported model for imbalance comparison: {model_name}")


def run_imbalance_comparison(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = 5,
) -> dict[str, Any]:
    """Compare none vs class_weight vs SMOTE by CV PR-AUC across models."""
    strategies = ["none", "class_weight", "smote"]
    model_names = ["logistic_regression", "xgboost", "random_forest"]
    results: dict[str, Any] = {}

    print("\nImbalance comparison (5-fold CV PR-AUC):")
    print(f"  {'Model':<22} {'none':>15} {'class_weight':>15} {'smote':>15} {'winner':>14}")
    print("  " + "-" * 83)

    best_overall_score = -1.0
    best_overall: tuple[str, str] = ("", "")

    for model_name in model_names:
        results[model_name] = {}
        row_cells = []
        best_strat = ""
        best_strat_pr = -1.0
        for strat in strategies:
            res = evaluate_cv(
                _make_imbalance_factory(model_name, strat), X_train, y_train, n_splits=n_splits
            )
            results[model_name][strat] = res["summary"]
            pr_mean = res["summary"]["pr_auc"]["mean"]
            pr_std = res["summary"]["pr_auc"]["std"]
            row_cells.append(f"{pr_mean:.3f}±{pr_std:.3f}".rjust(15))
            if pr_mean > best_strat_pr:
                best_strat_pr = pr_mean
                best_strat = strat
            if pr_mean > best_overall_score:
                best_overall_score = pr_mean
                best_overall = (model_name, strat)
        results[model_name]["winner_by_pr_auc"] = best_strat
        print(f"  {model_name:<22} {''.join(row_cells)} {best_strat:>14}")

    return {
        "metric": "pr_auc",
        "results": results,
        "overall_best": {
            "model": best_overall[0],
            "strategy": best_overall[1],
            "pr_auc": best_overall_score,
        },
    }


def select_final_model(imbalance_report: dict[str, Any]) -> dict[str, Any]:
    """Pick the final model by CV PR-AUC, preferring the simpler model if within 1 std."""
    results = imbalance_report["results"]
    candidates = []
    for model_name, strat_map in results.items():
        winner = strat_map["winner_by_pr_auc"]
        pr = strat_map[winner]["pr_auc"]
        roc = strat_map[winner]["roc_auc"]
        candidates.append(
            {
                "model": model_name,
                "imbalance_strategy": winner,
                "pr_auc_mean": pr["mean"],
                "pr_auc_std": pr["std"],
                "roc_auc_mean": roc["mean"],
                "roc_auc_std": roc["std"],
            }
        )

    best = max(candidates, key=lambda c: c["pr_auc_mean"])
    lr = next((c for c in candidates if c["model"] == "logistic_regression"), None)

    if lr is not None and (best["pr_auc_mean"] - lr["pr_auc_mean"]) <= best["pr_auc_std"]:
        selected = lr
        reason = (
            f"logistic_regression ({lr['imbalance_strategy']}) achieves CV PR-AUC "
            f"{lr['pr_auc_mean']:.3f}±{lr['pr_auc_std']:.3f}, which is within 1 std "
            f"({best['pr_auc_std']:.3f}) of the best model {best['model']} "
            f"({best['imbalance_strategy']}, {best['pr_auc_mean']:.3f}±{best['pr_auc_std']:.3f}); "
            "shipping the simpler model."
        )
    else:
        selected = best
        reason = (
            f"{best['model']} ({best['imbalance_strategy']}) achieves CV PR-AUC "
            f"{best['pr_auc_mean']:.3f}±{best['pr_auc_std']:.3f} and is more than 1 std "
            "ahead of logistic_regression."
        )

    # Parsimony check on imbalance strategy: prefer "none" if within 1 CV std of winner
    strat_map = results[selected["model"]]
    none_pr = strat_map["none"]["pr_auc"]
    win_pr = strat_map[selected["imbalance_strategy"]]["pr_auc"]
    if (
        selected["imbalance_strategy"] != "none"
        and (win_pr["mean"] - none_pr["mean"]) <= win_pr["std"]
    ):
        prev_strat = selected["imbalance_strategy"]
        selected["imbalance_strategy"] = "none"
        reason += (
            f" Within {selected['model']}, 'none' "
            f"(PR-AUC {none_pr['mean']:.3f}±{none_pr['std']:.3f}) "
            f"is within 1 std ({win_pr['std']:.3f}) of '{prev_strat}' "
            f"({win_pr['mean']:.3f}±{win_pr['std']:.3f}), so 'none' (no class_weight) is used."
        )

    print(f"\nModel selection: {selected['model']} ({selected['imbalance_strategy']})")
    print(f"  Reason: {reason}")
    return {
        "selected_model": selected["model"],
        "selected_imbalance_strategy": selected["imbalance_strategy"],
        "best_by_mean_pr_auc": best,
        "within_one_std_rule_applied": selected["model"] != best["model"],
        "reason": reason,
    }


def main() -> None:
    """Run 5-fold CV for all 4 candidate models and imbalance strategies."""
    X_train_raw, _, y_train, _ = load_and_split()

    candidates: dict[str, Callable[[], Any]] = {
        "majority_class": _make_majority_pipeline,
        "logistic_regression": _make_logistic_pipeline,
        "xgboost": _make_xgb_tuned_pipeline,
        "random_forest": _make_rf_pipeline,
    }

    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n_train": int(len(X_train_raw)),
        "positive_rate_train": float(y_train.mean()),
        "n_splits": 5,
        "random_state": RANDOM_STATE,
        "models": {},
    }

    print(f"5-fold Stratified CV on {len(X_train_raw)} training rows (test set untouched):")
    header = (
        f"  {'Model':<22} {'ROC-AUC':>15} {'PR-AUC':>15} {'Brier':>15} {'KS':>15} {'Rec@P50':>15}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))

    for name, factory in candidates.items():
        res = evaluate_cv(factory, X_train_raw, y_train, n_splits=5)
        report["models"][name] = {
            "summary": res["summary"],
            "folds": res["folds"],
            **(
                {"inner_best_params_per_fold": res["inner_best_params_per_fold"]}
                if "inner_best_params_per_fold" in res
                else {}
            ),
        }
        s = res["summary"]
        row = f"  {name:<22} " + " ".join(
            f"{s[k]['mean']:.3f}±{s[k]['std']:.3f}".rjust(15) for k in CV_METRIC_KEYS
        )
        print(row)

    report["imbalance_comparison"] = run_imbalance_comparison(X_train_raw, y_train, n_splits=5)
    report["model_selection"] = select_final_model(report["imbalance_comparison"])

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    CV_METRICS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved CV metrics -> {CV_METRICS_PATH}")


if __name__ == "__main__":
    main()
