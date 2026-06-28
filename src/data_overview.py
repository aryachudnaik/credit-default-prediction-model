import pandas as pd
import numpy as np

from src.config import RAW_DATA_PATH, LOAN_STATUS_MAP, TARGET_COLUMN


def load_raw_data(path=None):
    path = path or RAW_DATA_PATH
    print(f"Loading dataset from: {path}")
    df = pd.read_csv(path, low_memory=False)
    print(f"Shape: {df.shape}")
    print(f"\nFirst 5 rows:")
    print(df.head())
    return df


def create_target_flag(df, status_col="loan_status"):
    df[TARGET_COLUMN] = df[status_col].map(LOAN_STATUS_MAP)
    unknown = df[TARGET_COLUMN].isna().sum()
    if unknown > 0:
        print(f"Warning: {unknown} rows had unmapped loan_status values. Setting to 0.")
        df[TARGET_COLUMN] = df[TARGET_COLUMN].fillna(0).astype(int)
    print(f"\nTarget distribution:\n{df[TARGET_COLUMN].value_counts()}")
    print(f"Default rate: {df[TARGET_COLUMN].mean():.2%}")
    return df


def basic_inspect(df):
    print(f"\n=== Data Types ===")
    dtypes = df.dtypes.value_counts()
    for dtype, count in dtypes.items():
        print(f"  {dtype}: {count} columns")

    print(f"\n=== Missing Values (top 20) ===")
    missing = df.isnull().sum().sort_values(ascending=False).head(20)
    missing_pct = (missing / len(df) * 100).round(1)
    summary = pd.DataFrame({"missing_count": missing, "missing_pct": missing_pct})
    summary = summary[summary["missing_count"] > 0]
    print(summary.to_string())

    print(f"\n=== Summary Statistics (numeric) ===")
    print(df.describe().to_string())


def drop_high_missing(df, threshold=40):
    missing_pct = df.isnull().mean() * 100
    cols_to_drop = missing_pct[missing_pct > threshold].index.tolist()
    if cols_to_drop:
        print(f"\nDropping {len(cols_to_drop)} columns with >{threshold}% missing values:")
        for col in cols_to_drop:
            print(f"  - {col} ({missing_pct[col]:.1f}% missing)")
        df = df.drop(columns=cols_to_drop)
    else:
        print(f"\nNo columns exceed {threshold}% missing threshold.")
    return df


if __name__ == "__main__":
    df = load_raw_data()
    df = create_target_flag(df)
    basic_inspect(df)
    df = drop_high_missing(df)
    print(f"\nFinal shape after dropping high-missing columns: {df.shape}")
