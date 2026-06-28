from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "loan.csv"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
PROCESSED_DATA_PATH = PROCESSED_DATA_DIR / "loan_cleaned.csv"
MODEL_DIR = PROJECT_ROOT / "models"
NOTEBOOK_DIR = PROJECT_ROOT / "notebooks"
REPORT_DIR = PROJECT_ROOT / "reports"

DB_PATH = PROJECT_ROOT / "data" / "loans.db"

TARGET_COLUMN = "default_payment"
RANDOM_STATE = 42
TEST_SIZE = 0.2
SQL_SCRIPTS_DIR = PROJECT_ROOT / "sql"

COLUMN_NAMES = [
    "ID", "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
    "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
    TARGET_COLUMN,
]

FEATURE_MATRIX_PATH = PROCESSED_DATA_DIR / "feature_matrix.csv"
LR_MODEL_PATH = MODEL_DIR / "logistic_regression.joblib"
XGB_MODEL_PATH = MODEL_DIR / "xgboost_model.joblib"
MODEL_COMPARISON_PATH = REPORT_DIR / "model_comparison.csv"

FEATURE_DESCRIPTIONS = {
    "LIMIT_BAL": "Amount of given credit (NT dollar)",
    "SEX": "1=male, 2=female",
    "EDUCATION": "1=graduate, 2=university, 3=high school, 4=others, 5/6=unknown",
    "MARRIAGE": "1=married, 2=single, 3=others",
    "AGE": "Age in years",
    "PAY_0": "Repayment status in September (past due amount)",
    "PAY_2": "Repayment status in August",
    "PAY_3": "Repayment status in July",
    "PAY_4": "Repayment status in June",
    "PAY_5": "Repayment status in May",
    "PAY_6": "Repayment status in April",
    "BILL_AMT1": "Bill amount in September",
    "BILL_AMT2": "Bill amount in August",
    "BILL_AMT3": "Bill amount in July",
    "BILL_AMT4": "Bill amount in June",
    "BILL_AMT5": "Bill amount in May",
    "BILL_AMT6": "Bill amount in April",
    "PAY_AMT1": "Previous payment amount in September",
    "PAY_AMT2": "Previous payment amount in August",
    "PAY_AMT3": "Previous payment amount in July",
    "PAY_AMT4": "Previous payment amount in June",
    "PAY_AMT5": "Previous payment amount in May",
    "PAY_AMT6": "Previous payment amount in April",
}
