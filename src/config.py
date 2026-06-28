from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "loan.csv"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
PROCESSED_DATA_PATH = PROCESSED_DATA_DIR / "processed_data.csv"
MODEL_DIR = PROJECT_ROOT / "models"
NOTEBOOK_DIR = PROJECT_ROOT / "notebooks"
REPORT_DIR = PROJECT_ROOT / "reports"

DB_PATH = PROJECT_ROOT / "data" / "loans.db"

TARGET_COLUMN = "default_flag"
RANDOM_STATE = 42
TEST_SIZE = 0.2
SQL_SCRIPTS_DIR = PROJECT_ROOT / "sql"

LOAN_STATUS_MAP = {
    "Charged Off": 1,
    "Default": 1,
    "Late (31-120 days)": 1,
    "Does not meet the credit policy. Status:Charged Off": 1,
    "Fully Paid": 0,
    "Current": 0,
    "In Grace Period": 0,
    "Late (16-30 days)": 0,
    "Does not meet the credit policy. Status:Fully Paid": 0,
}
