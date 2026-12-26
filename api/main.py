"""FastAPI service exposing /health, /predict, and /explain via src.predict."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.predict import ApplicantFeatures, CreditRiskPredictor, get_predictor


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model_loaded: bool
    threshold: float


class PredictResponse(BaseModel):
    risk_probability: float = Field(description="Estimated P(bad credit) in [0, 1]")
    risk_class: Literal["bad", "good"]
    threshold: float = Field(description="Cost-based decision threshold from config.yaml")


class FeatureContribution(BaseModel):
    feature: str = Field(description="Engineered feature name")
    value: float = Field(description="Raw value of the originating input feature")
    shap_value: float = Field(description="SHAP contribution in log-odds; >0 pushes towards bad")


class ExplainResponse(PredictResponse):
    base_value: float = Field(description="Model base value in log-odds (before contributions)")
    contributions: list[FeatureContribution] = Field(
        description="Per-feature SHAP contributions, sorted by |shap_value| descending"
    )


_predictor: CreditRiskPredictor | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Load the saved pipeline, explainer, and threshold once at startup."""
    global _predictor
    _predictor = get_predictor()
    yield
    _predictor = None


app = FastAPI(title="Credit Risk Scoring API", version="1.0.0", lifespan=lifespan)


def _active_predictor() -> CreditRiskPredictor:
    return _predictor if _predictor is not None else get_predictor()


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Liveness/readiness probe."""
    pred = _active_predictor()
    return HealthResponse(status="ok", model_loaded=True, threshold=pred.threshold)


@app.post("/predict", response_model=PredictResponse)
def predict(features: ApplicantFeatures) -> PredictResponse:
    """Score one applicant from raw features and return risk probability + decision."""
    res = _active_predictor().predict(features, top_n=0)
    return PredictResponse(
        risk_probability=res["risk_probability"],
        risk_class=res["risk_class"],
        threshold=res["threshold"],
    )


@app.post("/explain", response_model=ExplainResponse)
def explain(features: ApplicantFeatures) -> ExplainResponse:
    """Score one applicant and return per-feature SHAP contributions."""
    res = _active_predictor().predict(features, top_n=None)
    return ExplainResponse(
        risk_probability=res["risk_probability"],
        risk_class=res["risk_class"],
        threshold=res["threshold"],
        base_value=res["base_value"],
        contributions=[FeatureContribution(**c) for c in res["contributions"]],
    )
