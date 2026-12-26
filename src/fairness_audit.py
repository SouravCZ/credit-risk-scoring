"""Group-wise approval and rejection audit on removed protected attributes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import yaml

from .data_prep import load_raw_data, prepare_dataframe
from .features import RANDOM_STATE, TEST_SIZE, build_target, stratified_split

ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT_DIR / "config.yaml"
MODELS_DIR = ROOT_DIR / "models"
FINAL_PIPELINE_PATH = MODELS_DIR / "final_pipeline.joblib"
AUDIT_PATH = MODELS_DIR / "protected_attr_audit.json"


def _group_rates(
    df: pd.DataFrame, col: str, label_map: dict[Any, str] | None = None
) -> list[dict[str, Any]]:
    rows = []
    for val, grp in df.groupby(col, observed=False):
        n = int(len(grp))
        approved = int((grp["pred"] == 0).sum())
        rejected = int((grp["pred"] == 1).sum())
        rows.append(
            {
                "group": label_map.get(val, str(val)) if label_map else str(val),
                "n": n,
                "actual_bad_rate": float(grp["y_true"].mean()),
                "approval_rate": float(approved / n),
                "rejection_rate": float(rejected / n),
            }
        )
    return rows


def main() -> None:
    """Audit held-out test predictions across removed protected attributes."""
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    threshold = float(cfg["decision_threshold"])
    pipeline = joblib.load(FINAL_PIPELINE_PATH)

    raw = prepare_dataframe(load_raw_data())
    y = build_target(raw)
    X_all = raw.drop(columns=["credit_risk"])
    _, X_test_all, _, y_test = stratified_split(
        X_all, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    proba = pipeline.predict_proba(X_test_all)[:, 1]
    pred = (proba >= threshold).astype(int)

    audit_df = X_test_all.copy()
    audit_df["y_true"] = y_test.to_numpy()
    audit_df["pred"] = pred
    audit_df["age_group"] = pd.cut(
        audit_df["age"],
        bins=[0, 24, 39, 59, 120],
        labels=["<25", "25-39", "40-59", "60+"],
    )

    sex_map = {
        1: "1: male divorced/separated",
        2: "2: female non-single or male single",
        3: "3: male married/widowed",
        4: "4: female single",
    }
    fw_map = {1: "1: yes (foreign worker)", 2: "2: no"}

    report = {
        "n_test": int(len(audit_df)),
        "threshold": threshold,
        "excluded_attributes": ["personal_status_sex", "foreign_worker", "age"],
        "groups": {
            "personal_status_sex": _group_rates(audit_df, "personal_status_sex", sex_map),
            "foreign_worker": _group_rates(audit_df, "foreign_worker", fw_map),
            "age_group": _group_rates(audit_df, "age_group"),
        },
        "limitations": [
            "Small group sizes in the n=200 test split "
            "(e.g. single-digit counts for some subgroups).",
            "Removing protected attributes does not eliminate disparity due to proxy variables "
            "(e.g. employment_duration, present_residence, housing, job).",
        ],
    }

    AUDIT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Protected-attribute audit on held-out test set (n={len(audit_df)}, t={threshold}):")
    for attr, rows in report["groups"].items():
        print(f"\n  [{attr}]")
        for r in rows:
            print(
                f"    {r['group']:<36} n={r['n']:>3}  "
                f"approve={r['approval_rate']:.3f}  reject={r['rejection_rate']:.3f}  "
                f"bad_rate={r['actual_bad_rate']:.3f}"
            )
    print(f"\nSaved audit -> {AUDIT_PATH}")


if __name__ == "__main__":
    main()
