# Credit Default Prediction Model

End-to-end credit risk project built on the Lending Club loan dataset. Predicts Probability of Default (PD) using Logistic Regression and XGBoost, with Weight of Evidence (WoE) feature selection and SHAP explainability — designed for a Risk Analyst portfolio.

## Phases

| Phase | Topic | Status |
|-------|-------|--------|
| 1 | Environment Setup & Data Acquisition | In progress |
| 2 | Exploratory Data Analysis (EDA) & SQL | Pending |
| 3 | Feature Engineering & WoE / IV | Pending |
| 4 | Model Building — Logistic Regression & XGBoost | Pending |
| 5 | Model Evaluation & Explainability (SHAP) | Pending |
| 6 | Final Deliverables & Portfolio Packaging | Pending |

## Project Structure

```text
credit-default-prediction-model/
├── data/
│   ├── raw/              # Original CSV (loan.csv), not committed
│   ├── processed/        # Cleaned feature tables, not committed
│   └── loans.db          # SQLite database (generated)
├── models/               # Trained model artifacts, not committed
├── notebooks/            # Exploration and experiments
├── reports/              # Metrics, plots, and analysis outputs
├── sql/                  # Business SQL queries
├── src/
│   ├── config.py         # Shared paths and settings
│   ├── data_overview.py  # Load, inspect, create target flag
│   ├── setup_db.py       # CSV → SQLite loader
│   ├── data.py           # Data loading and preprocessing
│   ├── train.py          # Training entry point
│   └── evaluate.py       # Evaluation helpers
├── requirements.txt
└── README.md
```

## Phase 1 — Setup & Data Acquisition

### 1. Download the Dataset

Get the **Lending Club Loan Dataset** from Kaggle:
- Search: [Lending Club Loan Data on Kaggle](https://www.kaggle.com/datasets)
- Download `loan.csv` (~400k rows, 75+ columns)
- Place it at `data/raw/loan.csv`

Alternative: Home Credit Default Risk dataset.

### 2. Run Data Overview

```powershell
python -m src.data_overview
```

This will:
- Load the CSV with `pd.read_csv()`
- Create a binary `default_flag` column from `loan_status`
- Print shape, dtypes, missing values, and summary statistics
- Drop columns with >40% missing values

### 3. Set Up SQLite Database

```powershell
python -m src.setup_db
```

Loads the cleaned CSV into a SQLite database at `data/loans.db` for SQL querying in Phase 2.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Target Variable

Maps `loan_status` → `default_flag`:

| loan_status | default_flag |
|---|---|
| Charged Off / Default | 1 |
| Fully Paid | 0 |
| Current / Grace Period | 0 |
| Late (16-30 days) | 0 |
| Late (31-120 days) | 1 |

Default rate is typically 10–20% (imbalanced).
