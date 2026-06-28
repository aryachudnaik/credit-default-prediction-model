import pandas as pd
import numpy as np

from src.config import RAW_DATA_PATH, PROCESSED_DATA_PATH, COLUMN_NAMES, TARGET_COLUMN, FEATURE_DESCRIPTIONS


def load_and_clean(path=None, save_path=None):
    path = path or RAW_DATA_PATH
    print(f"Loading dataset from: {path}")

    df = pd.read_csv(path, header=None, skiprows=2, names=COLUMN_NAMES)

    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)

    print(f"Shape: {df.shape}")
    print(f"\nFirst 5 rows:")
    print(df.head().to_string())

    if save_path:
        df.to_csv(save_path, index=False)
        print(f"\nCleaned CSV saved to: {save_path}")

    return df


def basic_inspect(df):
    print(f"\n=== Basic Info ===")
    print(f"Rows: {len(df)}, Columns: {len(df.columns)}")
    print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

    print(f"\n=== Data Types ===")
    for c in df.columns:
        print(f"  {c}: {df[c].dtype}")

    print(f"\n=== Missing Values ===")
    print(df.isnull().sum().sum())

    print(f"\n=== Column Descriptions ===")
    for c, desc in FEATURE_DESCRIPTIONS.items():
        if c in df.columns:
            print(f"  {c}: {desc}")

    print(f"\n=== Summary Statistics (numeric) ===")
    print(df.describe().to_string())

    print(f"\n=== Target Distribution ===")
    counts = df[TARGET_COLUMN].value_counts().sort_index()
    for k, v in counts.items():
        print(f"  {k}: {v} ({v / len(df) * 100:.1f}%)")
    print(f"  Default rate: {df[TARGET_COLUMN].mean():.2%}")


def feature_value_counts(df):
    print(f"\n=== Categorical Feature Distributions ===")
    for c in ["SEX", "EDUCATION", "MARRIAGE"]:
        print(f"\n  {c} ({FEATURE_DESCRIPTIONS.get(c, '')}):")
        for k, v in df[c].value_counts().sort_index().items():
            print(f"    {k}: {v}")


if __name__ == "__main__":
    df = load_and_clean(save_path=PROCESSED_DATA_PATH)
    basic_inspect(df)
    feature_value_counts(df)
    print(f"\nDone. Cleaned data ready at: {PROCESSED_DATA_PATH}")
