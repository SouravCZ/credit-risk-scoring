# Credit Risk Scoring

[![CI](https://github.com/SouravCZ/credit-risk-scoring/actions/workflows/ci.yml/badge.svg)](https://github.com/SouravCZ/credit-risk-scoring/actions/workflows/ci.yml)

End-to-end credit-risk classification on the corrected **South German Credit** dataset (UCI id=573, 1,000 loans: 700 `good`, 300 `bad`). Includes a leakage-safe scikit-learn `ColumnTransformer` pipeline (excluding protected attributes `personal_status_sex`, `foreign_worker`, and `age`), 5-fold stratified cross-validation, imbalance & calibration checks, cost-based thresholding, linear SHAP explanations, and a FastAPI service (`/health`, `/predict`, `/explain`).

> **Disclaimer:** Public benchmark dataset only — not a real lender's portfolio and not for real lending decisions. See [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

## Setup

```bash
pip install -r requirements.txt
# For linting and tests:
pip install -r requirements-dev.txt
```

## Reproduce

Run the full CV comparison, calibration + held-out test evaluation (with 1,000-resample bootstrap 95% CIs), SHAP explanation generation, and protected-attribute group audit in one command:

```bash
python -m src.train && python -m src.calibrate_and_test && python -m src.explain && python -m src.fairness_audit
```

Run tests and linter:

```bash
ruff check .
pytest -v
```

## Run the API

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Or with Docker (built and `/health`-verified in GitHub Actions CI):

```bash
docker compose up --build
```

### Endpoints

- `GET /health` — liveness check and active decision threshold (`0.18`)
- `POST /predict` — returns `risk_probability`, `risk_class` (`bad` / `good`), and `threshold`
- `POST /explain` — returns the prediction plus `base_value` and per-feature log-odds SHAP `contributions`

#### Example requests (17 non-protected raw survey features)

```bash
curl http://localhost:8000/health
```

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "status": 2, "duration": 48, "credit_history": 1, "purpose": 9,
    "amount": 6416, "savings": 1, "employment_duration": 5, "installment_rate": 4,
    "other_debtors": 1, "present_residence": 3, "property": 4,
    "other_installment_plans": 3, "housing": 1, "number_credits": 1,
    "job": 3, "people_liable": 2, "telephone": 1
  }'
```

```bash
curl -X POST http://localhost:8000/explain \
  -H "Content-Type: application/json" \
  -d '{
    "status": 2, "duration": 48, "credit_history": 1, "purpose": 9,
    "amount": 6416, "savings": 1, "employment_duration": 5, "installment_rate": 4,
    "other_debtors": 1, "present_residence": 3, "property": 4,
    "other_installment_plans": 3, "housing": 1, "number_credits": 1,
    "job": 3, "people_liable": 2, "telephone": 1
  }'
```

## Diagnostic Plots

### Cost vs. Decision Threshold (5-fold CV OOF)
![Cost vs Threshold](reports/cost_vs_threshold.png)

### SHAP Global Summary (Training Set, Non-Causal)
![SHAP Summary Beeswarm](reports/shap/shap_summary_beeswarm.png)
![SHAP Mean Abs Bar](reports/shap/shap_mean_abs_bar.png)

### SHAP Local Waterfall Example
![SHAP Waterfall Correct](reports/shap/waterfall_correct.png)
