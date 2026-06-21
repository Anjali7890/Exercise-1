# Loan Interest Rate Prediction
**AI Analyst Take-Home Exercise 1**

Predicting the interest rate offered to a loan applicant using their financial profile — built as a clean, end-to-end Python ML pipeline.

---

## Problem Statement

A consumer lending company wants to replace manual underwriting with a data-driven model that predicts the **interest rate (%)** to assign based on applicant and loan characteristics.

**Dataset:** 1,400 historical loan applications with 8 features and 1 continuous target (`interest_rate`).

---

## Repository Structure

```
exercise_1/
├── data/
│   └── loan_applications.csv        ← Input dataset
├── loan_rate_prediction.py          ← Complete pipeline (corrected + extended)
├── plots/
│   ├── interest_rate_dist.png
│   ├── loan_type_analysis.png
│   ├── predictors_vs_target.png
│   ├── actual_vs_predicted.png
│   ├── feature_importance.png
│   └── residual_analysis.png
├── WRITEUP.md                       ← Detailed findings and decisions
└── README.md                        ← This file
```

---

## Methodology

| Step | Action |
|------|--------|
| EDA | Distributions, missing values, correlation analysis |
| Cleaning | Removed impossible values, IQR outlier removal on target, FICO range filter |
| Imputation | Median for `credit_score`, `annual_income`, `loan_term_months` |
| Encoding | One-hot encoding for `loan_type` (nominal — no ordinal relationship) |
| Feature Engineering | `income_to_loan_ratio`, `debt_burden` (domain-driven) |
| Scaling | StandardScaler fit on train only → no data leakage |
| Modelling | Ridge Regression + Gradient Boosting |
| Evaluation | MAE, RMSE, R² on test set + 5-fold cross-validation |

---

## Bugs Fixed in Starter Code

| # | Bug | Severity |
|---|-----|----------|
| 1 | `groupby` result not `reset_index()`'d before chaining operations | Low |
| 2 | Credit score filter **inverted** — retained only invalid scores (≤300 or ≥850), destroying the dataset | Critical |
| 3 | `y_train` pandas index misaligned with `X_train_sc` numpy array in `cross_val_score` — silent data corruption across folds | Critical |

---

## Results

| Model | MAE | RMSE | R² |
|-------|-----|------|----|
| Ridge Regression | **1.287%** | **1.585%** | **0.556** |
| Gradient Boosting | 1.359% | 1.680% | 0.501 |

**5-Fold CV (Gradient Boosting):** R² = 0.456 ± 0.060 | MAE = 1.275% ± 0.077%

**Top predictive features:** `credit_score` > `loan_term_months` > `loan_amount` > `debt_burden`

---

## Setup

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
python loan_rate_prediction.py
```

---

## Key Findings

- **Credit score** is the strongest predictor — higher score → lower rate (correlation: -0.325)
- Interest rate distribution is right-skewed (skew = 4.13); outlier treatment was essential
- Ridge Regression outperformed Gradient Boosting, suggesting linear relationships dominate the signal
- Business and Education loan types carry slightly higher average rates
- R² of ~0.55 indicates room for improvement with richer features (e.g., existing debt obligations, payment history)
