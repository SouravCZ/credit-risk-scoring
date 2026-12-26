"""Inference helper: loads the saved pipeline once, validates input, and explains."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import joblib
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field

from .explain import explain_local
from .features import NOMINAL_COLUMNS, RAW_FEATURE_COLUMNS

ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT_DIR / "config.yaml"
MODELS_DIR = ROOT_DIR / "models"
FINAL_PIPELINE_PATH = MODELS_DIR / "final_pipeline.joblib"
EXPLAINER_PATH = MODELS_DIR / "shap_explainer.joblib"


class ApplicantFeatures(BaseModel):
    """Raw feature schema mirroring the South German Credit survey codes."""

    model_config = ConfigDict(extra="forbid")

    status: int = Field(
        ge=1, le=4, description="Checking account status (1=no account ... 4=200+ DM)"
    )
    duration: int = Field(ge=1, description="Loan duration in months")
    credit_history: int = Field(ge=0, le=4, description="Payment history (0=delay ... 4=all paid)")
    purpose: int = Field(ge=0, le=10, description="Loan purpose (0=other ... 10=business)")
    amount: int = Field(ge=0, description="Loan amount (DM)")
    savings: int = Field(ge=1, le=5, description="Savings balance (1=none ... 5=1000+ DM)")
    employment_duration: int = Field(
        ge=1, le=5, description="Employment duration (1=unemployed ... 5=7+ yrs)"
    )
    installment_rate: int = Field(ge=1, le=4, description="Debt burden ratio (1=35%+ ... 4=<20%)")
    personal_status_sex: int = Field(ge=1, le=4, description="Sex / marital status combination")
    other_debtors: int = Field(ge=1, le=3, description="(1=none, 2=co-applicant, 3=guarantor)")
    present_residence: int = Field(
        ge=1, le=4, description="Years at current address (1=<1yr ... 4=7+yrs)"
    )
    property: int = Field(ge=1, le=4, description="Property quality (1=none ... 4=real estate)")
    age: int = Field(ge=18, le=120, description="Age in years")
    other_installment_plans: int = Field(ge=1, le=3, description="(1=bank, 2=stores, 3=none)")
    housing: int = Field(ge=1, le=3, description="(1=for free, 2=rent, 3=own)")
    number_credits: int = Field(ge=1, le=4, description="Existing credits at bank (1=one ... 4=6+)")
    job: int = Field(ge=1, le=4, description="Skill level (1=unskilled ... 4=manager)")
    people_liable: int = Field(ge=1, le=2, description="People liable (1=3+, 2=0-2)")
    telephone: int = Field(ge=1, le=2, description="(1=no telephone, 2=registered)")
    foreign_worker: int = Field(ge=1, le=2, description="(1=yes, 2=no)")


class CreditRiskPredictor:
    """Loaded inference wrapper for prediction and SHAP explanation."""

    def __init__(
        self,
        pipeline: Any,
        explainer_state: dict[str, Any],
        threshold: float,
    ) -> None:
        self.pipeline = pipeline
        self.explainer_state = explainer_state
        self.threshold = float(threshold)

    @classmethod
    def from_disk(
        cls,
        pipeline_path: Path = FINAL_PIPELINE_PATH,
        explainer_path: Path = EXPLAINER_PATH,
        config_path: Path = CONFIG_PATH,
    ) -> "CreditRiskPredictor":
        if not pipeline_path.exists() or not explainer_path.exists():
            raise FileNotFoundError(
                "Model artifacts missing. Run `python -m src.calibrate_and_test` "
                "and `python -m src.explain`."
            )
        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        pipeline = joblib.load(pipeline_path)
        explainer_state = joblib.load(explainer_path)
        return cls(
            pipeline=pipeline,
            explainer_state=explainer_state,
            threshold=float(cfg["decision_threshold"]),
        )

    @staticmethod
    def validate_input(payload: ApplicantFeatures | dict[str, Any]) -> ApplicantFeatures:
        if isinstance(payload, ApplicantFeatures):
            return payload
        return ApplicantFeatures.model_validate(payload)

    @staticmethod
    def _originating_feature(feature: str) -> str:
        for nominal in NOMINAL_COLUMNS:
            if feature.startswith(nominal + "_"):
                return nominal
        return feature

    def predict(
        self,
        payload: ApplicantFeatures | dict[str, Any],
        top_n: int | None = 5,
    ) -> dict[str, Any]:
        """Validate one applicant, score risk, and return top SHAP drivers."""
        validated = self.validate_input(payload)
        raw_dict = validated.model_dump()
        df = pd.DataFrame([raw_dict], columns=RAW_FEATURE_COLUMNS)

        probability = float(self.pipeline.predict_proba(df)[0][1])
        risk_class: Literal["bad", "good"] = "bad" if probability >= self.threshold else "good"

        shap_out = explain_local(self.pipeline, self.explainer_state, df, top_n=top_n)
        drivers = [
            {
                "feature": item["feature"],
                "value": float(raw_dict[self._originating_feature(item["feature"])]),
                "shap_value": float(item["shap_value"]),
            }
            for item in shap_out["contributions"]
        ]

        return {
            "risk_probability": probability,
            "risk_class": risk_class,
            "threshold": self.threshold,
            "base_value": float(shap_out["base_value"]),
            "contributions": drivers,
        }


@lru_cache(maxsize=1)
def get_predictor() -> CreditRiskPredictor:
    """Load and cache the singleton ``CreditRiskPredictor``."""
    return CreditRiskPredictor.from_disk()


def predict_applicant(
    payload: ApplicantFeatures | dict[str, Any],
    top_n: int | None = 5,
) -> dict[str, Any]:
    """Convenience function using the cached predictor."""
    return get_predictor().predict(payload, top_n=top_n)
