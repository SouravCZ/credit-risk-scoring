"""Tests for src.predict inference helper."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from src.predict import CreditRiskPredictor, predict_applicant

ROOT = Path(__file__).resolve().parents[1]


def _sample_payload() -> dict:
    return json.loads((ROOT / "test_row_payload.json").read_text(encoding="utf-8"))["payload"]


def test_predict_applicant_valid() -> None:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    result = predict_applicant(_sample_payload(), top_n=5)

    assert 0.0 <= result["risk_probability"] <= 1.0
    assert result["risk_class"] in {"good", "bad"}
    assert result["threshold"] == float(cfg["decision_threshold"])
    expected_class = "bad" if result["risk_probability"] >= result["threshold"] else "good"
    assert result["risk_class"] == expected_class

    drivers = result["contributions"]
    assert len(drivers) == 5
    abs_vals = [abs(d["shap_value"]) for d in drivers]
    assert abs_vals == sorted(abs_vals, reverse=True)


def test_predict_validation_rejects_bad_input() -> None:
    bad = _sample_payload()
    bad["status"] = 99  # out of range 1..4
    with pytest.raises(ValidationError):
        CreditRiskPredictor.validate_input(bad)

    extra = _sample_payload()
    extra["unexpected_field"] = 1
    with pytest.raises(ValidationError):
        CreditRiskPredictor.validate_input(extra)
