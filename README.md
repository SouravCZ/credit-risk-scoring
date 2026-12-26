# Credit Risk Scoring

[![CI](https://github.com/SouravCZ/credit-risk-scoring/actions/workflows/ci.yml/badge.svg)](https://github.com/SouravCZ/credit-risk-scoring/actions/workflows/ci.yml)

End-to-end machine learning project: credit-risk classification on the
corrected **South German Credit** dataset (UCI id=573). The goal is a complete,
production-shaped pipeline — EDA, feature engineering, baseline and tuned
models, explainability, a serving API, and Docker — not just a notebook that
trains a model.

## Dataset

The corrected South German Credit dataset (UCI id=573) contains **1,000 loans**,
20 features, and the target `credit_risk` (`good` / `bad`). It is the corrected
version of the classic German Credit (Statlog) data and avoids its known coding
errors.

- Raw source: `data/raw/german_credit_data.csv` (merged from `ucimlrepo` id=573)
- Original raw artifacts: `data/raw/south-german-credit.zip`,
  `data/raw/uci_522/` (code table, R reader, `SouthGermanCredit.asc`)

Target balance (binary): `good` 700 (70%), `bad` 300 (30%) — moderately
imbalanced, so accuracy alone is not a meaningful metric.

## Project structure

```
credit-risk-scoring/
├── data/
│   ├── raw/          # raw CSV + original dataset artifacts
│   └── processed/    # engineered train/test matrices (CSV)
├── notebooks/
│   └── 01_eda.ipynb  # completed exploratory analysis
├── src/
│   ├── data_prep.py  # loading + validation of the raw data
│   ├── features.py   # encoding, transforms, stratified split
│   ├── train.py      # model training (Stage 3)
│   ├── evaluate.py   # metrics (Stage 3)
│   └── predict.py    # inference helper (Stage 6)
├── models/           # fitted artifacts (preprocessor, models)
├── api/
│   └── main.py       # FastAPI service (Stage 6)
├── tests/
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt --break-system-packages   # if needed/as configured
```

## Stage progress

| Stage | Status |
|---|---|
| EDA (`notebooks/01_eda.ipynb`) | done |
| Feature engineering (`src/features.py`) | done |
| Baseline model (`src/train.py`) | done |
| Improved model (`src/train_boosted.py`, XGBoost) | done |
| Explainability (`src/explain.py`, SHAP) | done |
| API (FastAPI) | pending |
| Improved model (XGBoost/LightGBM) | pending |
| Explainability (SHAP) | pending |
| API (FastAPI) | pending |
| Docker | pending |

## Feature engineering summary

- **Ordinal** (11): `status`, `credit_history`, `savings`, `employment_duration`,
  `installment_rate`, `present_residence`, `property`,
  `other_installment_plans`, `number_credits`, `job`, `people_liable`
  — passed through as their codebook-validated integer order.
- **Nominal** (6): `purpose`, `housing`, `personal_status_sex`,
  `other_debtors`, `telephone`, `foreign_worker` — one-hot encoded
  (drop-first); rare categories (<2% of rows) folded into `other`.
- **Numeric**: `amount` and `duration` log-transformed (right-skewed);
  all 3 numeric features standardised.

Train/test split is **80/20**, stratified on the target, `random_state=42`.
The fitted preprocessor is persisted (`models/preprocessor.joblib`) so the same
transform can be re-applied at inference time.

## Usage

```bash
python -m src.data_prep        # validate raw data
python -m src.features         # build features, split, save artifacts
python -m src.train            # baseline logistic regression
python -m src.train_boosted    # tuned XGBoost + comparison vs baseline
python -m src.explain          # SHAP global + local explanations, sanity check
```