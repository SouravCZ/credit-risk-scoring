# Model Card: South German Credit Risk Classifier

## Dataset Provenance
- **Dataset:** Corrected South German Credit dataset (UCI Machine Learning Repository id=573, Grömping 2019), correcting coding errors in the classic Statlog German Credit data (UCI id=144, Hofmann 1994).
- **Size & Balance:** 1,000 loans, 20 raw survey features, binary target `credit_risk` (`good`: 700 / 70%, `bad`: 300 / 30%).
- **Scope:** Public academic benchmark from historical German credit records; **not a real lender's portfolio**.

## Method
- **Split:** Stratified 80/20 split (`random_state=42`): 800 training rows, 200 held-out test rows (untouched until final evaluation).
- **Leakage-Safe Preprocessing:** Single `sklearn.compose.ColumnTransformer` fit strictly inside each training fold:
  - Ordinal (11): `SimpleImputer(strategy="most_frequent")`
  - Skewed numeric (`duration`, `amount`): `SimpleImputer(strategy="median")` → `np.log1p` → `StandardScaler`
  - Age (`age`): `SimpleImputer(strategy="median")` → `StandardScaler`
  - Nominal (6): `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(min_frequency=0.02, handle_unknown="infrequent_if_exist", drop="if_binary")`
- **Shipped Model:** `LogisticRegression(max_iter=1000, class_weight="balanced")` with `StandardScaler` and `CalibratedClassifierCV(method="sigmoid", cv=3)`, selected via 5-fold stratified CV and the 1-std parsimony rule.
- **Decision Threshold:** `0.185` (minimizes expected cost on calibrated 5-fold CV out-of-fold predictions under a 5:1 FN:FP cost ratio).

## Cross-Validation Results (800 Training Rows, 5-Fold Stratified CV)

### Baseline Model Comparison (`models/cv_metrics.json`)

| Model | ROC-AUC | PR-AUC | Brier | KS | Recall@P50 |
|---|---:|---:|---:|---:|---:|
| `majority_class` | 0.500±0.000 | 0.300±0.000 | 0.300±0.000 | 0.000±0.000 | 0.000±0.000 |
| `logistic_regression` | 0.792±0.030 | 0.616±0.051 | 0.164±0.011 | 0.487±0.074 | 0.767±0.109 |
| `xgboost` (nested CV) | 0.793±0.041 | 0.630±0.057 | 0.165±0.016 | 0.528±0.055 | 0.800±0.077 |
| `random_forest` | 0.795±0.042 | 0.627±0.080 | 0.165±0.011 | 0.523±0.070 | 0.796±0.079 |

### Imbalance Strategy Comparison by CV PR-AUC (`models/cv_metrics.json`)

| Model | `none` | `class_weight` | `smote` | Winner |
|---|---:|---:|---:|---|
| `logistic_regression` | 0.616±0.051 | **0.618±0.054** | 0.609±0.058 | `class_weight` |
| `xgboost` | 0.630±0.057 | **0.634±0.049** | 0.613±0.058 | `class_weight` |
| `random_forest` | 0.627±0.080 | **0.631±0.057** | 0.586±0.064 | `class_weight` |

**Model Choice:** `xgboost` (`class_weight`) has the highest mean CV PR-AUC (`0.634±0.049`), while `logistic_regression` (`class_weight`) achieves `0.618±0.054` — a difference of `0.016`, well within 1 std (`0.049`). Per the parsimony rule, the simpler `logistic_regression` (`class_weight`) model is shipped.

### Calibration Comparison on CV Brier (`models/test_metrics.json`)

| Variant | CV Brier | CV ROC-AUC |
|---|---:|---:|
| `uncalibrated` | 0.1865±0.0150 | 0.7923±0.0300 |
| `sigmoid` (kept) | **0.1640±0.0083** | 0.7917±0.0301 |
| `isotonic` | 0.1642±0.0109 | 0.7901±0.0350 |

`sigmoid` calibration reduced CV Brier by `0.0225` (> `0.5 * std` of `0.0075`), so it was retained.

## Cost Assumptions (`config.yaml` & `models/threshold_metrics.json`)
- **Cost Matrix:** Approving a bad borrower (False Negative) costs **5.0**; rejecting a good borrower (False Positive) costs **1.0** (5:1 ratio, documented in UCI Statlog German Credit, Hofmann 1994, UCI id=144; not present in local `data/raw/uci_522/` files, so explicitly configured in `config.yaml`).
- **CV OOF Sensitivity (uncalibrated LR + `class_weight`):**
  - 3:1 ratio: best `t=0.410`, min cost `0.4225` (vs `0.4588` at `t=0.50`)
  - 5:1 ratio: best `t=0.155`, min cost `0.5138` (vs `0.6363` at `t=0.50`)
  - 10:1 ratio: best `t=0.155`, min cost `0.5513` (vs `1.0800` at `t=0.50`)
- On calibrated (`sigmoid`) CV OOF predictions at 5:1, the cost-minimizing threshold is **`0.185`**.

## Held-Out Test Set Results (n=200, `models/test_metrics.json`)
- **ROC-AUC:** `0.7417` (lower than CV `0.7917`, reflecting small-sample variance on n=200)
- **PR-AUC:** `0.5404`
- **Brier Score:** `0.1770`
- **KS Statistic:** `0.3738`
- **Recall @ Precision ≥ 50%:** `0.6167`
- **At chosen threshold `0.185` (5:1 cost ratio):**
  - Confusion Matrix: `TN=58`, `FP=82`, `FN=8`, `TP=52`
  - Overall Accuracy: `0.5500`
  - `bad` (class 1): precision `0.3881`, recall `0.8667`, F1 `0.5361`
  - `good` (class 0): precision `0.8788`, recall `0.4143`, F1 `0.5631`
  - Expected cost per applicant: **`0.6100`** (vs **`0.9700`** at `t=0.50`)

## Limitations
- **Small sample:** 1,000 total loans (800 train / 200 test) leads to noticeable variance between CV and test metrics.
- **No temporal split:** Random stratified split does not test out-of-time generalization or macroeconomic drift.
- **No fairness audit:** Sensitive/proxy attributes (`personal_status_sex`, `age`, `foreign_worker`) are included as raw survey features; no disparate impact or equalized-odds audit was performed.
- **SHAP is not causal:** Linear SHAP values explain log-odds associations in the model and split attribution across correlated predictors (e.g., `duration` and `amount`).
- **Not for real lending decisions:** This is a benchmark educational/engineering project and must not be used for production underwriting.
