# Write-up — Loan Interest Rate Prediction

## Part 1 — Exploratory Data Analysis

**Shape & types:** 1,400 rows, 9 columns. `application_id` is a unique string ID (no duplicates). `loan_type` is the only categorical feature (5 levels). All other columns are numeric, though `credit_score`, `annual_income`, and `loan_term_months` were stored as `float64` because of NaNs.

**Missing values:** `credit_score` (70), `annual_income` (69), `loan_term_months` (70) — roughly 5% each, no missingness in the remaining columns.

**Target distribution (`interest_rate`):** Before cleaning, the histogram (`outputs/interest_rate_dist_raw.png`) looks bimodal/spiky because of a small number of extreme values sitting on suspicious round numbers — exactly **0.05**, **0.10**, **35.0**, and **50.0** — far from the bulk of the data (mean ≈ 12%, std ≈ 4.3%). After removing these (Part 2), the distribution (`interest_rate_dist_clean.png`) is roughly bell-shaped with a mild right skew, centered around 11–12%.

**`loan_type` imbalance:** Personal (569) and Home (414) dominate; Auto (205), Education (138), and Business (74) are progressively rarer — see `loan_type_distribution.png`. Business loans are ~7.7x rarer than Personal loans, which matters for the model: it will have much less signal to learn Business-loan pricing behaviour, and any importance/coefficient estimate for that category should be treated with wider uncertainty.

**`credit_score` / `annual_income` vs `interest_rate`:** `rate_vs_credit_income.png` (plotted on the raw data, before cleaning, so the anomalies are visible) shows a clear negative relationship between credit score and rate — higher credit score, lower rate — which is also the strongest correlation in the dataset (r ≈ -0.33). `annual_income` vs rate shows no visible relationship (r ≈ -0.08); income doesn't appear to drive pricing much once you can see past the outliers/sentinel values plotted at income = -999 and rate = 0.05/0.10/35/50.

## Part 2 — Data Cleaning & Preprocessing

**Impossible values found and how they were handled** (all converted to `NaN`, then imputed in the same step as genuine missing values — see rationale below):
| Column | Invalid values found | Rule applied |
|---|---|---|
| `years_employed` | 8 rows at exactly `-5` | Valid range ≥ 0 |
| `credit_score` | 6 rows at `900` or `999` | Valid range [300, 850] (standard FICO-style band) |
| `annual_income` | 8 rows at exactly `-999` | Valid range > 0 |

**Outlier detection on `interest_rate`:** Used the standard 1.5×IQR rule. Q1 = 10.28, Q3 = 13.49, IQR = 3.21, giving bounds **[5.46, 18.30]**. This flagged 48 rows (≈3.4% of the data) — the same suspicious round-number values noted in the EDA (0.05, 0.10, 35.0, 50.0). These were **removed**, not capped: capping would invent a specific, made-up rate for what looks like corrupted data entry rather than a genuine extreme underwriting decision, so removal is the more defensible choice here.

**Missing value imputation:** Median imputation for `credit_score`, `annual_income`, `loan_term_months`, and `years_employed` (the last one only had the 8 "impossible" rows converted to NaN above). Median was chosen over mean because all of these columns had visible outliers/skew, and the median is more robust to that. For `loan_term_months`, which only takes a handful of discrete values (12/24/.../120 months), the median naturally lands on a valid value (48), so this doesn't introduce nonsensical fractional terms the way a mean might have.

**Encoding & scaling:** `loan_type` is a nominal (unordered) category, so it was **one-hot encoded** rather than label-encoded — label encoding would have implied a false numeric ordering between loan types (e.g. that "Business" > "Auto" in some meaningful sense), which would actively mislead the linear model. Numeric features were standardised (`StandardScaler`, fit on train only) via a `ColumnTransformer` that leaves the 0/1 one-hot columns untouched, since scaling those is unnecessary.

## Part 3 — Review of the Starter Code

The starter code had three issues flagged in inline comments. I verified each empirically rather than taking the comment at face value, since two of them turned out not to actually be bugs in the current pandas/scikit-learn versions:

| Flag | Verdict | Detail |
|---|---|---|
| "BUG 1" — `groupby().mean()` produces a MultiIndex | **Not a bug.** Tested directly: a single-key, single-column groupby returns a plain `Index`, not a `MultiIndex`. The bar plot works correctly as written. Kept a defensive `reset_index()` anyway since it costs nothing. |
| "BUG 2" — inverted `credit_score` filter | **Real bug.** The line kept only scores `<= 300` or `>= 850` (the invalid ones) instead of dropping them. Fixed (see Part 2). |
| "BUG 3" — `cross_val_score` misaligning a numpy array against a pandas Series with a shuffled index | **Not a bug.** Tested directly: running CV with the original (post-split, non-contiguous) index vs. a reset index produced bit-for-bit identical fold scores. `cross_val_score` indexes pandas objects positionally internally, so there's no misalignment. Kept a defensive `reset_index(drop=True)` regardless, as cheap insurance against this being version-dependent. |

**An additional, unflagged bug found:** `df = df[df['annual_income'] > 0]` was meant to drop the `-999` sentinel rows, but in pandas `NaN > 0` evaluates to `False`. This meant the filter was *also* silently dropping all 69 rows with genuinely missing `annual_income` — before the script's own later imputation step ever got a chance to run on them. The fix in Part 2 (convert invalid values to NaN, impute everything together) avoids this entirely by construction.

**Other changes:** switched `loan_type` from label encoding to one-hot encoding (methodology fix, not a "bug" per se — see Part 2); scaling restricted to numeric columns only; added a third model (Random Forest) for comparison; added a Ridge coefficient plot alongside the tree-model feature importances so the linear model's behaviour is interpretable too.

## Part 4 — Model Building & Evaluation

Three models were trained: Ridge Regression, Random Forest, and Gradient Boosting. Test-set results:

| Model | MAE | RMSE | R² |
|---|---|---|---|
| **Ridge Regression** | **1.242** | **1.561** | **0.478** |
| Gradient Boosting | 1.326 | 1.651 | 0.417 |
| Random Forest | 1.350 | 1.691 | 0.388 |

**Ridge Regression was the best model** on this dataset, and by a meaningful margin. This is a useful finding in itself: it suggests the true relationship between these features and `interest_rate` is close to linear/additive, and the tree-based models are overfitting to noise in a fairly small (1,352-row) training set rather than capturing real nonlinear structure. With more data, the gap might close or reverse.

**5-fold cross-validation on Ridge Regression** (the best model): R² scores of [0.519, 0.552, 0.620, 0.568, 0.473] → **mean R² = 0.546 ± 0.049**. The CV mean (0.546) being noticeably higher than the single test-set R² (0.478) is mostly a function of the modest dataset size — a 20% test split is only ~270 rows, so a single split's R² is fairly volatile; the 5-fold average is the more reliable estimate of generalisation performance.

**Feature importance (Ridge standardised coefficients, `ridge_coefficients.png`):** `credit_score` has by far the largest (negative) coefficient — higher credit score strongly predicts a lower rate, consistent with the EDA correlation. `loantype_Business` has the largest positive coefficient (Business loans priced highest), followed by `loantype_Education`. `loantype_Personal` and `loantype_Home` push rates down. `annual_income` has a modest negative effect. Engineered features (`income_to_loan_ratio`, `monthly_payment_est`) and `applicant_age`/`years_employed`/`loan_amount`/`loan_term_months` all have small effects by comparison.

## Part 5 — Business Interpretation

**Which profiles get the highest rates?** Applicants with lower credit scores and those taking out Business or Education loans see the highest predicted rates. The credit-score effect is standard, defensible risk-based pricing. The loan-type effect is worth scrutinising further: Business loans are also the rarest category (74 rows), so the model has the least data to learn that segment's true risk profile — the size of that coefficient may be partly genuine risk and partly noise from a small sample. I'd want more Business-loan data, or at minimum a wider confidence interval, before treating that premium as confirmed company policy.

**Is this fair?** Pricing mainly on credit score and loan type, with at most a modest income effect, looks broadly defensible as risk-based pricing rather than something tied to a protected characteristic — but the dataset doesn't include any demographic fields, so it's not possible to check directly for disparate impact (e.g. whether credit score itself correlates with a protected group in this applicant population). That check should happen against the company's actual underwriting data before this model is trusted in production.

**What data would improve the model?** An R² of ~0.55 (CV) means roughly half the variance in assigned rates is still unexplained by these 7 raw fields. Likely missing signal: existing debt-to-income or other liabilities, payment history / delinquency record (richer than a single credit score snapshot), loan purpose detail within each `loan_type`, collateral/LTV for secured loans (Home, Auto), and macro factors (the prevailing base rate at the time of each application, if applications span a period when rates moved).

**Monitoring in production:** Track prediction error (MAE/RMSE) on a rolling window of new applications against the rate actually offered, watch for input drift on `credit_score` and `annual_income` distributions (the two strongest predictors — drift there is the most consequential), and periodically check predicted rates by `loan_type` and by credit-score band for unexpected jumps, especially for the low-volume Business segment. Given the fairness question above, I'd also recommend a regular fairness audit against demographic data if/when the company is able to source it for that population, even though it isn't available in this exercise's dataset.

## Files in this submission
- `starter_code/loan_rate_prediction.py` — complete, runnable end-to-end pipeline (fixed + extended starter)
- `outputs/` — all plots (`interest_rate_dist_raw.png`, `interest_rate_dist_clean.png`, `loan_type_distribution.png`, `avg_rate_by_type.png`, `rate_vs_credit_income.png`, `feature_importance.png`, `ridge_coefficients.png`) and `model_results.csv`
- `data/loan_applications.csv` — unmodified source data
