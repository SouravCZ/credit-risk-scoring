# Model Card: South German Credit Risk Classifier

## Dataset Provenance
- **Dataset:** Corrected South German Credit dataset (UCI Machine Learning Repository id=573, Grömping 2019), correcting coding errors in the classic Statlog German Credit data (UCI id=144, Hofmann 1994).
- **Size & Balance:** 1,000 loans, binary target `credit_risk` (`good`: 700 / 70%, `bad`: 300 / 30%).
- **Scope:** Public academic benchmark from historical German credit records; **not a real lender's portfolio**.

## Model Inputs & Protected Attributes
The raw dataset contains 20 predictors. The shipped model uses **17 inputs** and excludes 3 protected/sensitive attributes:
- **Ordinal (11):** `status`, `credit_history`, `savings`, `employment_duration`, `installment_rate`, `present_residence`, `property`, `other_installment_plans`, `number_credits`, `job`, `people_liable`
- **Numeric (2):** `duration`, `amount` (log1p-transformed and standardized)
- **Nominal (4):** `purpose`, `housing`, `other_debtors`, `telephone` (one-hot encoded with `min_frequency=0.02`, `handle_unknown="infrequent_if_exist"`)
- **Excluded (3):**
  - `personal_status_sex` (sex / marital status) — excluded as a protected attribute.
  - `foreign_worker` (nationality / immigration status) — excluded as a protected attribute.
  - `age` — excluded as a protected class under fair-lending rules (e.g., ECOA) and because it correlates with `employment_duration` / `present_residence`.

**Metric change from removing these 3 attributes** (uncalibrated Logistic Regression, `none` imbalance):
- 20 features: CV ROC-AUC `0.792±0.030`, CV PR-AUC `0.616±0.051`; Test ROC-AUC `0.7463`, Test PR-AUC `0.5572`, Test Brier `0.1788`, Test expected cost `0.6750`.
- 17 features: CV ROC-AUC `0.793±0.033`, CV PR-AUC `0.614±0.066`; Test ROC-AUC `0.7518`, Test PR-AUC `0.5656`, Test Brier `0.1764`, Test expected cost `0.6050`.

## Method
- **Split:** Stratified 80/20 split (`random_state=42`): 800 training rows, 200 held-out test rows.
- **Leakage-Safe Preprocessing:** Single `sklearn.compose.ColumnTransformer` fit strictly inside each training fold.
- **Shipped Model:** Uncalibrated `LogisticRegression(max_iter=1000, class_weight=None)` with `StandardScaler`.
- **Decision Threshold:** `0.18` (minimizes expected cost on 5-fold CV OOF predictions under a 5:1 FN:FP cost ratio).

## Cross-Validation Results (800 Training Rows, 5-Fold Stratified CV, 17 Features)

### Baseline Model Comparison (`models/cv_metrics.json`)

| Model | ROC-AUC | PR-AUC | Brier | KS | Recall@P50 |
|---|---:|---:|---:|---:|---:|
| `majority_class` | 0.500±0.000 | 0.300±0.000 | 0.300±0.000 | 0.000±0.000 | 0.000±0.000 |
| `logistic_regression` | 0.793±0.033 | 0.614±0.066 | 0.165±0.014 | 0.491±0.068 | 0.787±0.105 |
| `xgboost` (nested CV) | 0.796±0.043 | 0.632±0.056 | 0.162±0.017 | 0.529±0.060 | 0.804±0.096 |
| `random_forest` | 0.792±0.039 | 0.632±0.074 | 0.165±0.011 | 0.522±0.057 | 0.787±0.040 |

### Imbalance Strategy Comparison by CV PR-AUC (`models/cv_metrics.json`)

| Model | `none` | `class_weight` | `smote` | Winner |
|---|---:|---:|---:|---|
| `logistic_regression` | **0.614±0.066** | 0.613±0.065 | 0.607±0.071 | `none` |
| `xgboost` | 0.632±0.056 | **0.634±0.051** | 0.622±0.057 | `class_weight` |
| `random_forest` | **0.632±0.074** | 0.617±0.040 | 0.603±0.052 | `none` |

**Model & Imbalance Choice:** `xgboost` (`class_weight`) has mean CV PR-AUC `0.634±0.051`, while `logistic_regression` (`none`) achieves `0.614±0.066` (difference `0.020 <= 0.051`, within 1 std). Per the parsimony rule, `logistic_regression` with no `class_weight` (`none`) is shipped.

### Calibration Comparison on CV Brier (`models/test_metrics.json`)

| Variant | CV Brier | CV ROC-AUC |
|---|---:|---:|
| `uncalibrated` (kept) | **0.1653±0.0136** | 0.7932±0.0334 |
| `sigmoid` | 0.1654±0.0102 | 0.7915±0.0326 |
| `isotonic` | 0.1655±0.0126 | 0.7888±0.0320 |

Neither `sigmoid` nor `isotonic` beat the uncalibrated model on CV Brier, so calibration was dropped. (Earlier calibration gains observed when `class_weight="balanced"` was active—`0.1865` down to `0.1640`—only corrected the prior distortion introduced by `class_weight="balanced"`.)

## Cost Assumptions & Baselines (`config.yaml`, `models/threshold_metrics.json`, `models/test_metrics.json`)
- **Cost Matrix Source:** The 5:1 cost matrix (FN = 5.0 for approving a bad borrower, FP = 1.0 for rejecting a good borrower) is **not** documented in the South German Credit (`ucimlrepo` id=573) files; it is **inherited from the original Statlog German Credit documentation**: Hofmann, H. (1994). *Statlog (German Credit Data)*. UCI Machine Learning Repository (id=144), `https://doi.org/10.24432/C5NC77`.
- **CV OOF Sensitivity (`logistic_regression`, `none`):**
  - 3:1 ratio: best `t=0.235`, min cost `0.4225` (naive `1/(1+3)=0.250` cost `0.4375`; best trivial `reject_all` `0.7000`; `approve_all` `0.9000`)
  - 5:1 ratio: best `t=0.180`, min cost `0.5288` (naive `1/(1+5)=0.167` cost `0.5275`; best trivial `reject_all` `0.7000`; `approve_all` `1.5000`)
  - 10:1 ratio: best `t=0.050`, min cost `0.5925` (naive `1/(1+10)=0.091` cost `0.6363`; best trivial `reject_all` `0.7000`; `approve_all` `3.0000`)
- **Held-out Test Cost Comparison at 5:1 (n=200):**
  - Model at `t=0.180`: **`0.6050`** (95% CI `[0.4400, 0.7700]`)
  - Naive uncalibrated threshold `1/(1+5) = 0.1667`: `0.5900`
  - Model at `t=0.500`: `0.8900`
  - Best trivial policy (`reject_all`): `0.7000` (`approve_all`: `1.5000`)
  - **Plain-language takeaway:** At `t=0.180`, the model improves expected cost over the best trivial policy (`reject_all`, `0.7000`) by **`0.0950`** per applicant (`13.6%`), while rejecting **`47.1%` (`66 / 140`, 95% CI `[38.6%, 55.6%]`) of good borrowers** (`TN=74, FP=66, FN=11, TP=49`; `bad` precision `0.4261`, `bad` recall `0.8167`; `good` precision `0.8706`, `good` recall `0.5286`).

## CV vs. Held-Out Test (with 1,000-Resample Bootstrap 95% CIs)

| Metric | 5-Fold CV (mean ± std) | Held-Out Test (n=200) | Test 95% Bootstrap CI |
|---|---:|---:|---:|
| ROC-AUC | 0.7932 ± 0.0334 | 0.7518 | [0.6713, 0.8227] |
| PR-AUC | 0.6141 ± 0.0655 | 0.5656 | [0.4371, 0.7089] |
| Brier | 0.1653 ± 0.0136 | 0.1764 | [0.1452, 0.2082] |
| KS | 0.4911 ± 0.0682 | 0.3905 | [0.3054, 0.5407] |
| Recall@P50 | 0.7875 ± 0.1046 | 0.6167 | [0.3199, 0.8971] |

**Explaining the CV-to-Test Gap:** Every CV mean lies well inside the corresponding 95% bootstrap confidence interval of the held-out test set. With only `n=200` test loans (`60` bad loans), sampling variance is wide (e.g., ±0.08 on ROC-AUC and ±0.14 on PR-AUC), so the observed drop from CV (`0.7932` ROC-AUC) to test (`0.7518`) is consistent with small-sample variance rather than data leakage.

## Group-Wise Audit on Excluded Attributes (`models/protected_attr_audit.json`, n=200, t=0.18)

| Attribute | Group | n | Actual Bad Rate | Approval Rate | Rejection Rate |
|---|---|---:|---:|---:|---:|
| `personal_status_sex` | 1: male divorced/separated | 8 | 0.375 | 0.500 | 0.500 |
| `personal_status_sex` | 2: female non-single or male single | 64 | 0.297 | 0.391 | 0.609 |
| `personal_status_sex` | 3: male married/widowed | 113 | 0.283 | 0.460 | 0.540 |
| `personal_status_sex` | 4: female single | 15 | 0.400 | 0.267 | 0.733 |
| `foreign_worker` | 1: yes (foreign worker) | 6 | 0.167 | 0.667 | 0.333 |
| `foreign_worker` | 2: no | 194 | 0.304 | 0.418 | 0.582 |
| `age_group` | <25 | 35 | 0.486 | 0.314 | 0.686 |
| `age_group` | 25-39 | 111 | 0.270 | 0.423 | 0.577 |
| `age_group` | 40-59 | 42 | 0.262 | 0.476 | 0.524 |
| `age_group` | 60+ | 12 | 0.167 | 0.583 | 0.417 |

**Audit Limits:** Subgroup counts in the `n=200` test set are very small (e.g., `n=6` for `foreign_worker=1`, `n=8` for `personal_status_sex=1`), and excluding protected attributes does not eliminate group disparities because remaining features (`employment_duration`, `present_residence`, `housing`, `job`) act as proxies.

## Limitations
- **Small sample:** 1,000 total loans (800 train / 200 test) produces wide confidence intervals and unstable subgroup estimates.
- **No temporal split:** Random stratified split does not evaluate out-of-time drift.
- **Proxy variables remain:** Removing `personal_status_sex`, `foreign_worker`, and `age` reduces direct use but does not guarantee fairness.
- **SHAP is not causal:** Linear SHAP values explain log-odds associations and split attribution across correlated predictors (e.g., `duration` and `amount`).
- **Not for real lending decisions:** Benchmark/engineering project only.
