"""Cost-based decision threshold selection on CV out-of-fold predictions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from sklearn.metrics import confusion_matrix

from .features import load_and_split
from .train import _make_imbalance_factory, evaluate_cv

ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT_DIR / "config.yaml"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
THRESHOLD_METRICS_PATH = MODELS_DIR / "threshold_metrics.json"
COST_PLOT_PATH = REPORTS_DIR / "cost_vs_threshold.png"


def expected_cost_per_applicant(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float,
    fn_cost: float,
    fp_cost: float = 1.0,
) -> float:
    """Compute average misclassification cost per applicant at ``threshold``."""
    y_pred = (y_proba >= threshold).astype(int)
    _, fp, fn, _ = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float((fn_cost * fn + fp_cost * fp) / len(y_true))


def trivial_policy_costs(
    y_true: np.ndarray,
    fn_cost: float,
    fp_cost: float = 1.0,
) -> dict[str, float]:
    """Expected cost per applicant for approve-all and reject-all policies."""
    pos_rate = float(np.mean(y_true))
    approve_all = float(fn_cost * pos_rate)
    reject_all = float(fp_cost * (1.0 - pos_rate))
    return {
        "approve_all": approve_all,
        "reject_all": reject_all,
        "best_trivial": min(approve_all, reject_all),
    }


def sweep_thresholds(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    ratios: list[float],
    fp_cost: float = 1.0,
    thresholds: np.ndarray | None = None,
    uncalibrated_proba: np.ndarray | None = None,
) -> dict[str, Any]:
    """Sweep thresholds and compute expected cost curves for each FN:FP ratio."""
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.95, 181)

    uncal = y_proba if uncalibrated_proba is None else uncalibrated_proba
    curves: dict[str, dict[str, Any]] = {}
    for ratio in ratios:
        fn_cost = ratio * fp_cost
        costs = [
            expected_cost_per_applicant(y_true, y_proba, float(t), fn_cost=fn_cost, fp_cost=fp_cost)
            for t in thresholds
        ]
        best_idx = int(np.argmin(costs))
        naive_t = 1.0 / (1.0 + ratio)
        trivial = trivial_policy_costs(y_true, fn_cost=fn_cost, fp_cost=fp_cost)
        curves[f"{ratio:g}:1"] = {
            "fn_cost": float(fn_cost),
            "fp_cost": float(fp_cost),
            "best_threshold": float(thresholds[best_idx]),
            "min_expected_cost": float(costs[best_idx]),
            "cost_at_0_50": float(
                expected_cost_per_applicant(y_true, y_proba, 0.50, fn_cost=fn_cost, fp_cost=fp_cost)
            ),
            "naive_threshold": float(naive_t),
            "naive_uncalibrated_cost": float(
                expected_cost_per_applicant(
                    y_true, uncal, naive_t, fn_cost=fn_cost, fp_cost=fp_cost
                )
            ),
            "approve_all_cost": trivial["approve_all"],
            "reject_all_cost": trivial["reject_all"],
            "best_trivial_cost": trivial["best_trivial"],
            "costs": costs,
        }
    return {"thresholds": thresholds.tolist(), "curves": curves}


def plot_cost_curves(
    sweep: dict[str, Any],
    out_path: Path = COST_PLOT_PATH,
    primary_ratio: str = "5:1",
) -> None:
    """Save expected cost vs threshold plot with trivial and naive baselines."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    thresholds = sweep["thresholds"]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for label, curve in sweep["curves"].items():
        ax.plot(
            thresholds,
            curve["costs"],
            label=(
                f"Model {label} (min={curve['min_expected_cost']:.3f} "
                f"@ t={curve['best_threshold']:.2f})"
            ),
        )
        ax.axvline(curve["best_threshold"], linestyle="--", alpha=0.35)

    if primary_ratio in sweep["curves"]:
        p = sweep["curves"][primary_ratio]
        ax.axhline(
            p["reject_all_cost"],
            color="tab:red",
            linestyle=":",
            label=f"Reject-all ({primary_ratio}) = {p['reject_all_cost']:.3f}",
        )
        ax.axhline(
            p["approve_all_cost"],
            color="tab:purple",
            linestyle=":",
            label=f"Approve-all ({primary_ratio}) = {p['approve_all_cost']:.3f}",
        )
        ax.scatter(
            [p["naive_threshold"]],
            [p["naive_uncalibrated_cost"]],
            color="black",
            zorder=5,
            label=(
                f"Naive uncal 1/(1+r)={p['naive_threshold']:.3f} "
                f"({p['naive_uncalibrated_cost']:.3f})"
            ),
        )

    ax.set_xlabel("Decision threshold P(bad)")
    ax.set_ylabel("Expected cost per applicant (CV OOF)")
    ax.set_title("Expected Misclassification Cost vs. Decision Threshold (5-fold CV OOF)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    """Compute optimal cost-based threshold on 5-fold CV OOF predictions."""
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    model_name = cfg["model"]["name"]
    strategy = cfg["model"]["imbalance_strategy"]
    fp_cost = float(cfg["cost_matrix"]["fp_cost"])
    fn_cost = float(cfg["cost_matrix"]["fn_cost"])
    primary_ratio = fn_cost / fp_cost
    ratios = [float(r) for r in cfg["cost_matrix"]["sensitivity_ratios"]]
    if primary_ratio not in ratios:
        ratios.append(primary_ratio)

    X_train_raw, _, y_train, _ = load_and_split()
    res = evaluate_cv(
        _make_imbalance_factory(model_name, strategy), X_train_raw, y_train, n_splits=5
    )
    oof_proba = np.asarray(res["oof_proba"], dtype=float)
    y_arr = y_train.to_numpy()

    sweep = sweep_thresholds(y_arr, oof_proba, ratios=ratios, fp_cost=fp_cost)
    plot_cost_curves(sweep, COST_PLOT_PATH)

    primary_key = f"{primary_ratio:g}:1"
    chosen_threshold = round(sweep["curves"][primary_key]["best_threshold"], 4)

    cfg["decision_threshold"] = chosen_threshold
    CONFIG_PATH.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    summary_out = {
        "model": model_name,
        "imbalance_strategy": strategy,
        "primary_cost_ratio": primary_key,
        "chosen_threshold": chosen_threshold,
        "ratios": {
            label: {k: v for k, v in curve.items() if k != "costs"}
            for label, curve in sweep["curves"].items()
        },
        "plot_path": str(COST_PLOT_PATH.relative_to(ROOT_DIR)).replace("\\", "/"),
    }
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    THRESHOLD_METRICS_PATH.write_text(json.dumps(summary_out, indent=2), encoding="utf-8")

    print(f"Cost-based threshold selection ({model_name} + {strategy}, CV OOF n={len(y_arr)}):")
    for label, curve in sweep["curves"].items():
        print(
            f"  Ratio {label:<6} -> best_t={curve['best_threshold']:.3f}, "
            f"min_cost={curve['min_expected_cost']:.4f} (vs {curve['cost_at_0_50']:.4f} @ t=0.50)"
        )
    print(f"Chosen threshold ({primary_key}): {chosen_threshold}")
    print(f"Saved plot -> {COST_PLOT_PATH}")
    print(f"Updated {CONFIG_PATH} and saved {THRESHOLD_METRICS_PATH}")


if __name__ == "__main__":
    main()
