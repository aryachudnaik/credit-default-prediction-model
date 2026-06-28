# Credit Default Prediction Model

End-to-end credit risk project using the **UCI Default of Credit Card Clients** dataset. Predicts Probability of Default (PD) using Logistic Regression and XGBoost, with Weight of Evidence (WoE) feature selection and SHAP explainability.

**Models:** Logistic Regression (AUC=0.765) | XGBoost (AUC=0.771) | Gini=0.54

## Phases

| Phase | Topic | Status |
|-------|-------|--------|
| 1 | Environment Setup & Data Acquisition | Complete |
| 2 | Exploratory Data Analysis (EDA) & SQL | Complete |
| 3 | Feature Engineering & WoE / IV | Complete |
| 4 | Model Building — Logistic Regression & XGBoost | Complete |
| 5 | Model Evaluation & Explainability (SHAP) | Complete |

## Project Structure

```
credit-default-prediction-model/
├── data/
│   ├── raw/              # Original CSV (loan.csv)
│   ├── processed/        # Cleaned data + feature matrix
│   └── loans.db          # SQLite database
├── models/               # Trained model artifacts
│   ├── logistic_regression.joblib
│   ├── xgboost_model.joblib
│   ├── lr_scaler.joblib
│   └── lr_coefficients.csv
├── notebooks/
│   └── eda_plots.py      # EDA visualisation script
├── reports/              # All plots, metrics, SQL results
│   ├── 01-12_eda_*.png   # EDA visualisations
│   ├── 13_woe_iv*.png    # WoE/IV top features
│   ├── 14_roc_curve.png  # ROC curve comparison
│   ├── 15_ks_statistic.png
│   ├── shap_plots/       # SHAP summary + waterfall
│   ├── model_metrics.csv
│   ├── model_comparison.csv
│   ├── woe_iv_report.csv
│   └── sql_query_results.txt
├── sql/
│   └── sql_queries.sql   # 15 business SQL queries
├── src/
│   ├── config.py
│   ├── data_overview.py  # Load, clean, inspect
│   ├── setup_db.py       # CSV -> SQLite loader
│   ├── run_eda.py        # EDA entry point
│   ├── features.py       # Feature engineering
│   ├── woe_iv.py         # WoE/IV calculation
│   ├── run_feature_engineering.py
│   ├── train.py          # LR + XGBoost training
│   └── evaluate.py       # Metrics + SHAP
├── requirements.txt
└── README.md
```

## Dataset

**UCI Default of Credit Card Clients** — 30,000 credit card accounts in Taiwan.

| Attribute | Value |
|---|---|
| Rows | 30,000 |
| Features | 24 |
| Target | `default_payment` (1 = default, 0 = no default) |
| Default rate | 22.12% |
| Missing values | None |

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run All Phases

### Phase 1: Data Overview & SQLite Setup
```powershell
python -m src.data_overview
python -m src.setup_db
```

### Phase 2: EDA & SQL
```powershell
python -m src.run_eda
```
Generates 12 visualisations + runs 15 SQL queries.

### Phase 3: Feature Engineering & WoE/IV
```powershell
python -m src.run_feature_engineering
```
Creates 61 features, ranks them by predictive power (IV).

### Phase 4: Train Models
```powershell
python -m src.train
```
Trains Logistic Regression + XGBoost with cross-validation.

### Phase 5: Evaluate & Explain
```powershell
python -m src.evaluate
```
Computes AUC, Gini, KS, PSI, and generates SHAP plots.

## Results

| Model | AUC | Gini | KS | F1 (Default) | Precision (Default) | Recall (Default) |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.765 | 0.530 | 0.400 | 0.508 | 0.438 | 0.603 |
| XGBoost | 0.771 | 0.542 | 0.416 | 0.531 | 0.475 | 0.601 |

### Top Predictive Features (by IV)
1. **PAY_0** (Repayment status in Sept) — IV=0.88 — strongest risk signal
2. **PAY_max** (Worst repayment status) — IV=0.80
3. **PAY_ever_delinquent** — IV=0.72
4. **PAY_3, PAY_4, PAY_5** — Strong predictive power
5. **LIMIT_BAL_log, PAYMENT_total, PAYMENT_avg** — Medium predictive power

### Key Business Insights
- **Delinquency is the #1 risk indicator:** Default rate jumps from 13% (current) to 69% (2 months past due)
- **Higher credit limits correlate with lower default rates**
- **Younger borrowers (18-24) have the highest default risk (26%)**
- **XGBoost slightly outperforms Logistic Regression** (+0.006 AUC), but LR remains more interpretable for regulatory use
- **SHAP analysis confirms repayment behaviour features dominate predictions**
