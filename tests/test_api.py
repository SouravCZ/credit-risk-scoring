"""Tests for the FastAPI endpoints (/health, /predict, /explain)."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from api.main import app

ROOT = Path(__file__).resolve().parents[1]
client = TestClient(app)


def _sample_payload() -> dict:
    return json.loads((ROOT / "test_row_payload.json").read_text(encoding="utf-8"))["payload"]


def test_health_endpoint() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert 0.0 < body["threshold"] < 1.0


def test_predict_valid_and_invalid() -> None:
    ok_resp = client.post("/predict", json=_sample_payload())
    assert ok_resp.status_code == 200
    data = ok_resp.json()
    assert 0.0 <= data["risk_probability"] <= 1.0
    assert data["risk_class"] in {"good", "bad"}

    bad_payload = _sample_payload()
    bad_payload["duration"] = 0  # below ge=1
    bad_resp = client.post("/predict", json=bad_payload)
    assert bad_resp.status_code == 422


def test_explain_valid_and_invalid() -> None:
    ok_resp = client.post("/explain", json=_sample_payload())
    assert ok_resp.status_code == 200
    data = ok_resp.json()
    assert "base_value" in data
    assert len(data["contributions"]) > 0

    missing_field = _sample_payload()
    missing_field.pop("status")
    bad_resp = client.post("/explain", json=missing_field)
    assert bad_resp.status_code == 422
