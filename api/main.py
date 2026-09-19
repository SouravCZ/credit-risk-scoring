"""FastAPI service exposing the trained credit-risk model (Stage 6).

Two POST endpoints, both accepting *raw* applicant features (the pre-encoding
survey codes, as in ``data/raw/german_credit_data.csv``):

* ``POST /predict``  -> risk probability, risk class and the decision
  threshold used;
* ``POST /explain``  -> the same prediction plus per-feature SHAP
  contributions, using the TreeExplainer persisted in Stage 5.

The preprocessor, XGBoost model and explainer are loaded once at startup from
``models/``. Inputs are validated by a Pydantic schema that mirrors the 20
raw features with their codebook ranges. No authentication; a minimal local
service by design.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.features import restore_preprocessor

ROOT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT_DIR / "models"

# Operating point used for every evaluation so far (Stage 4 + threshold
# sweep). Returned in the response so callers can compare across versions.
DECISION_THRESHOLD = 0.5

_state: dict[str, Any] = {}


class ApplicantFeatures(BaseModel):
    """Raw feature schema, mirroring the South German Credit survey codes."""

    model_config = ConfigDict(extra="forbid")

    status: int = Field(ge=1, le=4, description="Checking account status (1=no account ... 4=200+ DM)")
    duration: int = Field(ge=1, description="Loan duration in months")
    credit_history: int = Field(ge=0, le=4, description="Payment history (0=delay ... 4=all paid at this bank)")
    purpose: int = Field(ge=0, le=10, description="Loan purpose (0=other ... 10=business)")
    amount: int = Field(ge=0, description="Loan amount (DM)")
    savings: int = Field(ge=1, le=5, description="Savings balance (1=none ... 5=1000+ DM)")
    employment_duration: int = Field(ge=1, le=5, description="Employment duration (1=unemployed ... 5=7+ yrs)")
    installment_rate: int = Field(ge=1, le=4, description="Debt burden ratio (1=35%+ ... 4=<20%)")
    personal_status_sex: int = Field(ge=1, le=4, description="Sex / marital status combination")
    other_debtors: int = Field(ge=1, le=3, description="(1=none, 2=co-applicant, 3=guarantor)")
    present_residence: int = Field(ge=1, le=4, description="Years at current address (1=<1yr ... 4=7+yrs)")
    property: int = Field(ge=1, le=4, description="Property quality (1=none ... 4=real estate)")
    age: int = Field(ge=18, le=120, description="Age in years")
    other_installment_plans: int = Field(ge=1, le=3, description="(1=bank, 2=stores, 3=none)")
    housing: int = Field(ge=1, le=3, description="(1=for free, 2=rent, 3=own)")
    number_credits: int = Field(ge=1, le=4, description="Existing credits at bank (1=one ... 4=6+)")
    job: int = Field(ge=1, le=4, description="Skill level (1=unskilled ... 4=manager)")
    people_liable: int = Field(ge=1, le=2, description="People liable (1=3+, 2=0-2)")
    telephone: int = Field(ge=1, le=2, description="(1=no telephone, 2=registered)")
    foreign_worker: int = Field(ge=1, le=2, description="(1=yes, 2=no)")


class PredictResponse(BaseModel):
    risk_probability: float = Field(description="Estimated P(bad credit) in [0, 1]")
    risk_class: Literal["bad", "good"]
    threshold: float = Field(description="Decision threshold applied to the probability")


class FeatureContribution(BaseModel):
    feature: str = Field(description="Engineered feature name")
    value: float = Field(description="Raw value of the originating input feature")
    shap_value: float = Field(description="SHAP contribution in log-odds; >0 pushes towards bad")


class ExplainResponse(PredictResponse):
    base_value: float = Field(description="Model base value in log-odds (before feature contributions)")
    contributions: list[FeatureContribution] = Field(
        description="Per-feature SHAP contributions, sorted by |shap_value| descending"
    )


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Load Artifacts and verify feature-pipeline/model agreement at startup."""
    try:
        preprocessor = restore_preprocessor()
        model = joblib.load(MODELS_DIR / "xgboost_model.joblib")
        explainer = joblib.load(MODELS_DIR / "shap_explainer.joblib")
    except FileNotFoundError as exc:
        raise RuntimeError(
            "Artifacts missing. Run: python -m src.features; python -m src.train_boosted;"
            " python -m src.explain"
        ) from exc

    if list(model.feature_names_in_) != list(preprocessor.feature_names):
        raise RuntimeError("Preprocessor and model disagree on feature order.")

    _state["preprocessor"] = preprocessor
    _state["model"] = model
    _state["explainer"] = explainer
    yield
    _state.clear()


app = FastAPI(title="Credit Risk Scoring API", version="1.0.0", lifespan=lifespan)


def _to_raw_frame(features: ApplicantFeatures) -> pd.DataFrame:
    """Build a 1-row DataFrame with the exact raw columns the preprocessor expects."""
    preprocessor = _state["preprocessor"]
    columns = preprocessor.ordinal_columns + preprocessor.nominal_columns
    columns += preprocessor.numeric_columns
    return pd.DataFrame([features.model_dump()], columns=columns)


def _predict_score(features: ApplicantFeatures) -> tuple[float, int]:
    """Return (P(bad), predicted class) at DECISION_THRESHOLD."""
    preprocessor = _state["preprocessor"]
    model = _state["model"]

    X = preprocessor.transform(_to_raw_frame(features))
    if list(X.columns) != list(model.feature_names_in_):
        raise HTTPException(
            status_code=500,
            detail="Engineered feature order does not match the model's expectation.",
        )
    probability = float(model.predict_proba(X)[0][1])
    label = int(probability >= DECISION_THRESHOLD)
    return probability, label


def _originating_feature(feature: str) -> str:
    """Map an engineered column back to the raw input field it came from."""
    for nominal in _state["preprocessor"].nominal_columns:
        if feature.startswith(nominal + "_"):
            return nominal
    return feature


@app.post("/predict", response_model=PredictResponse)
def predict(features: ApplicantFeatures) -> PredictResponse:
    """Score one applicant from raw features and return risk + class."""
    probability, label = _predict_score(features)
    return PredictResponse(
        risk_probability=probability,
        risk_class="bad" if label else "good",
        threshold=DECISION_THRESHOLD,
    )


@app.post("/explain", response_model=ExplainResponse)
def explain(features: ApplicantFeatures) -> ExplainResponse:
    """Score one applicant and return the per-feature SHAP explanation."""
    probability, label = _predict_score(features)

    preprocessor = _state["preprocessor"]
    explainer = _state["explainer"]
    X = preprocessor.transform(_to_raw_frame(features))

    explanation = explainer(X)  # Shape: (1, n_features) SHAP explanation
    shap_values = explanation.values[0]
    base_value = float(explanation.base_values[0])

    raw_row = features.model_dump()
    contributions = []
    for feature, shap_value in zip(X.columns, shap_values):
        origin = _originating_feature(feature)
        contributions.append(
            FeatureContribution(
                feature=feature,
                value=float(raw_row[origin]),
                shap_value=float(shap_value),
            )
        )
    contributions.sort(key=lambda c: abs(c.shap_value), reverse=True)

    return ExplainResponse(
        risk_probability=probability,
        risk_class="bad" if label else "good",
        threshold=DECISION_THRESHOLD,
        base_value=base_value,
        contributions=contributions,
    )