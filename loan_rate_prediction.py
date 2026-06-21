

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import warnings
warnings.filterwarnings('ignore')

DATA_PATH = "loan_applications.csv"
OUT       = "output"

df = pd.read_csv(DATA_PATH)
print("1. RAW DATA OVERVIEW")
print("=" * 60)
print(f"Shape: {df.shape}")
print(f"\nColumn dtypes:\n{df.dtypes}")
print(f"\nFirst 5 rows:\n{df.head()}")
print(f"\nMissing values:\n{df.isnull().sum()}")
print(f"\nDescriptive statistics:\n{df.describe()}")


print("\n" + "=" * 60)
print("2. EDA")
print("=" * 60)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(df['interest_rate'], bins=40, kde=True, ax=axes[0], color='steelblue')
axes[0].set_title("Interest Rate Distribution")
axes[0].set_xlabel("Interest Rate (%)")
sns.boxplot(y=df['interest_rate'], ax=axes[1], color='lightcoral')
axes[1].set_title("Interest Rate — Box Plot")
plt.suptitle("Target Variable: interest_rate", fontweight='bold')
plt.tight_layout()
plt.savefig(f"{OUT}interest_rate_dist.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"Interest rate: mean={df['interest_rate'].mean():.2f}%, "
      f"std={df['interest_rate'].std():.2f}%, "
      f"skew={df['interest_rate'].skew():.3f}")

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
loan_counts = df['loan_type'].value_counts()
loan_counts.plot(kind='bar', ax=axes[0], color='steelblue', edgecolor='white')
axes[0].set_title("Loan Type — Count")
axes[0].set_xlabel("Loan Type")
axes[0].tick_params(axis='x', rotation=30)

avg_rate_by_type = (
    df.groupby('loan_type')['interest_rate']
    .mean()
    .reset_index()
    .rename(columns={'interest_rate': 'avg_interest_rate'})
    .sort_values('avg_interest_rate', ascending=False)
)
axes[1].bar(avg_rate_by_type['loan_type'], avg_rate_by_type['avg_interest_rate'],
            color='coral', edgecolor='white')
axes[1].set_title("Avg Interest Rate by Loan Type")
axes[1].set_xlabel("Loan Type")
axes[1].set_ylabel("Avg Rate (%)")
axes[1].tick_params(axis='x', rotation=30)
plt.suptitle("Loan Type Analysis", fontweight='bold')
plt.tight_layout()
plt.savefig(f"{OUT}loan_type_analysis.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"\nLoan type counts:\n{loan_counts}")

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
df_sample = df.dropna(subset=['credit_score', 'annual_income', 'interest_rate'])
axes[0].scatter(df_sample['credit_score'], df_sample['interest_rate'],
                alpha=0.3, s=12, color='steelblue')
axes[0].set_xlabel("Credit Score")
axes[0].set_ylabel("Interest Rate (%)")
axes[0].set_title("Credit Score vs Interest Rate")

axes[1].scatter(df_sample['annual_income'], df_sample['interest_rate'],
                alpha=0.3, s=12, color='seagreen')
axes[1].set_xlabel("Annual Income (USD)")
axes[1].set_ylabel("Interest Rate (%)")
axes[1].set_title("Annual Income vs Interest Rate")
plt.suptitle("Key Predictors vs Target", fontweight='bold')
plt.tight_layout()
plt.savefig(f"{OUT}predictors_vs_target.png", dpi=150, bbox_inches='tight')
plt.close()

corr_cs  = df_sample['credit_score'].corr(df_sample['interest_rate'])
corr_inc = df_sample['annual_income'].corr(df_sample['interest_rate'])
print(f"\nCorrelation — credit_score vs interest_rate: {corr_cs:.3f}")
print(f"Correlation — annual_income vs interest_rate: {corr_inc:.3f}")


print("\n" + "=" * 60)
print("3. CLEANING & PREPROCESSING")
print("=" * 60)

df_clean = df.copy()

df_clean = df_clean[df_clean['years_employed'] >= 0]
df_clean = df_clean[df_clean['annual_income'] > 0]
df_clean = df_clean[df_clean['applicant_age'] >= 18]
df_clean = df_clean[df_clean['loan_amount'] > 0]
df_clean = df_clean[df_clean['loan_term_months'] > 0]
print(f"After impossible-value removal: {len(df_clean)} rows")

Q1 = df_clean['interest_rate'].quantile(0.25)
Q3 = df_clean['interest_rate'].quantile(0.75)
IQR = Q3 - Q1
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR
print(f"Interest rate IQR bounds: [{lower:.2f}%, {upper:.2f}%]")
n_outliers = ((df_clean['interest_rate'] < lower) | (df_clean['interest_rate'] > upper)).sum()
print(f"Outliers removed: {n_outliers}")
df_clean = df_clean[(df_clean['interest_rate'] >= lower) & (df_clean['interest_rate'] <= upper)].copy()
print(f"After interest_rate outlier removal: {len(df_clean)} rows")

df_clean = df_clean[
    (df_clean['credit_score'].isna()) |
    ((df_clean['credit_score'] >= 300) & (df_clean['credit_score'] <= 850))
].copy()
print(f"After credit_score range filter (300–850): {len(df_clean)} rows")

impute_cols = ['credit_score', 'annual_income', 'loan_term_months']
for col in impute_cols:
    n_missing = df_clean[col].isna().sum()
    median_val = df_clean[col].median()
    df_clean[col] = df_clean[col].fillna(median_val)
    if n_missing > 0:
        print(f"  Imputed {n_missing} missing values in '{col}' with median={median_val:.1f}")

print(f"\nMissing values after imputation: {df_clean.isnull().sum().sum()}")


print("\n" + "=" * 60)
print("4. FEATURE ENGINEERING")
print("=" * 60)

df_encoded = pd.get_dummies(df_clean, columns=['loan_type'], drop_first=True)

df_encoded['income_to_loan_ratio'] = df_encoded['annual_income'] / (df_encoded['loan_amount'] + 1)
df_encoded['debt_burden'] = df_encoded['loan_amount'] / (df_encoded['annual_income'] + 1)

loan_dummies = [c for c in df_encoded.columns if c.startswith('loan_type_')]
base_features = ['applicant_age', 'years_employed', 'credit_score',
                 'annual_income', 'loan_amount', 'loan_term_months',
                 'income_to_loan_ratio', 'debt_burden']
features = base_features + loan_dummies
target = 'interest_rate'

X = df_encoded[features].copy()
y = df_encoded[target].copy()
print(f"Features: {features}")
print(f"Dataset size for modelling: {X.shape}")


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

y_train_arr = y_train.reset_index(drop=True).to_numpy()
y_test_arr  = y_test.reset_index(drop=True).to_numpy()

print(f"\nTrain size: {X_train_sc.shape[0]}, Test size: {X_test_sc.shape[0]}")


print("\n" + "=" * 60)
print("6. MODEL RESULTS")
print("=" * 60)

models = {
    "Ridge Regression": Ridge(alpha=1.0),
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=300, learning_rate=0.05,
        max_depth=4, random_state=42
    )
}

results = {}
for name, model in models.items():
    model.fit(X_train_sc, y_train_arr)
    preds = model.predict(X_test_sc)
    mae  = mean_absolute_error(y_test_arr, preds)
    rmse = np.sqrt(mean_squared_error(y_test_arr, preds))
    r2   = r2_score(y_test_arr, preds)
    results[name] = {'MAE': mae, 'RMSE': rmse, 'R2': r2, 'preds': preds}
    print(f"{name:25s} → MAE: {mae:.3f}  RMSE: {rmse:.3f}  R²: {r2:.4f}")


print("\n" + "=" * 60)
print("7. 5-FOLD CROSS-VALIDATION (Gradient Boosting)")
print("=" * 60)

gb_cv = GradientBoostingRegressor(
    n_estimators=300, learning_rate=0.05, max_depth=4, random_state=42
)
cv_scores = cross_val_score(
    gb_cv, X_train_sc, y_train_arr,
    cv=5, scoring='r2'
)
print(f"CV R² scores: {cv_scores.round(4)}")
print(f"Mean CV R²:   {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

cv_mae = cross_val_score(
    gb_cv, X_train_sc, y_train_arr,
    cv=5, scoring='neg_mean_absolute_error'
)
print(f"Mean CV MAE:  {(-cv_mae).mean():.4f} ± {(-cv_mae).std():.4f}")



fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, (name, res) in zip(axes, results.items()):
    ax.scatter(y_test_arr, res['preds'], alpha=0.4, s=12, color='steelblue')
    mn, mx = y_test_arr.min(), y_test_arr.max()
    ax.plot([mn, mx], [mn, mx], 'r--', lw=1.5, label='Perfect fit')
    ax.set_xlabel("Actual Interest Rate (%)")
    ax.set_ylabel("Predicted Interest Rate (%)")
    ax.set_title(f"{name}\nR²={res['R2']:.4f}  MAE={res['MAE']:.3f}%")
    ax.legend()
plt.suptitle("Actual vs Predicted — Test Set", fontweight='bold')
plt.tight_layout()
plt.savefig(f"{OUT}actual_vs_predicted.png", dpi=150, bbox_inches='tight')
plt.close()

gb_fitted = models["Gradient Boosting"]
importances = pd.Series(gb_fitted.feature_importances_, index=features)
importances = importances.sort_values(ascending=True)

plt.figure(figsize=(9, 5))
colors = ['steelblue' if v < importances.quantile(0.75) else 'coral'
          for v in importances.values]
importances.plot(kind='barh', color=colors)
plt.title("Feature Importances — Gradient Boosting", fontweight='bold')
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig(f"{OUT}feature_importance.png", dpi=150, bbox_inches='tight')
plt.close()

gb_preds = results["Gradient Boosting"]['preds']
residuals = y_test_arr - gb_preds
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].scatter(gb_preds, residuals, alpha=0.35, s=12, color='steelblue')
axes[0].axhline(0, color='red', lw=1.5, linestyle='--')
axes[0].set_xlabel("Predicted Rate (%)")
axes[0].set_ylabel("Residual")
axes[0].set_title("Residuals vs Predicted")
sns.histplot(residuals, bins=35, kde=True, ax=axes[1], color='seagreen')
axes[1].set_xlabel("Residual")
axes[1].set_title("Residual Distribution")
plt.suptitle("Gradient Boosting — Residual Analysis", fontweight='bold')
plt.tight_layout()
plt.savefig(f"{OUT}residual_analysis.png", dpi=150, bbox_inches='tight')
plt.close()


plt.savefig(os.path.join(OUT, "interest_rate_dist.png"), dpi=150, bbox_inches='tight')

plt.savefig(os.path.join(OUT, "loan_type_analysis.png"), dpi=150, bbox_inches='tight')

plt.savefig(os.path.join(OUT, "predictors_vs_target.png"), dpi=150, bbox_inches='tight')

plt.savefig(os.path.join(OUT, "actual_vs_predicted.png"), dpi=150, bbox_inches='tight')

plt.savefig(os.path.join(OUT, "feature_importance.png"), dpi=150, bbox_inches='tight')

plt.savefig(os.path.join(OUT, "residual_analysis.png"), dpi=150, bbox_inches='tight')