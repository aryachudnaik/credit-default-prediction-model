import pandas as pd
import numpy as np

from src.config import PROCESSED_DATA_PATH, TARGET_COLUMN, RANDOM_STATE


PAY_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLS = ["BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6"]
PAY_AMT_COLS = ["PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"]

CAT_COLS = ["SEX", "EDUCATION", "MARRIAGE"]
DROP_COLS = ["ID"]


def load_clean_data(path=None):
    df = pd.read_csv(path or PROCESSED_DATA_PATH)
    return df


def create_payment_behaviour_features(df):
    df["PAY_avg"] = df[PAY_COLS].mean(axis=1)
    df["PAY_max"] = df[PAY_COLS].max(axis=1)
    df["PAY_min"] = df[PAY_COLS].min(axis=1)
    df["PAY_delinquent_months"] = (df[PAY_COLS] > 0).sum(axis=1)
    df["PAY_ever_delinquent"] = (df["PAY_delinquent_months"] > 0).astype(int)
    df["PAY_severe_delinquency"] = (df[PAY_COLS] >= 2).any(axis=1).astype(int)
    return df


def create_bill_features(df):
    df["BILL_total"] = df[BILL_COLS].sum(axis=1)
    df["BILL_avg"] = df[BILL_COLS].mean(axis=1)
    df["BILL_max"] = df[BILL_COLS].max(axis=1)
    df["BILL_trend"] = df["BILL_AMT6"] - df["BILL_AMT1"]
    return df


def create_payment_amount_features(df):
    df["PAYMENT_total"] = df[PAY_AMT_COLS].sum(axis=1)
    df["PAYMENT_avg"] = df[PAY_AMT_COLS].mean(axis=1)
    df["PAYMENT_max"] = df[PAY_AMT_COLS].max(axis=1)
    return df


def create_payment_ratio_features(df):
    for i, (bill_col, pay_col) in enumerate(zip(BILL_COLS, PAY_AMT_COLS), 1):
        df[f"RATIO_{i}"] = np.where(
            df[bill_col] > 0,
            (df[pay_col] / df[bill_col]).clip(0, 5),
            0,
        )
    ratio_cols = [f"RATIO_{i}" for i in range(1, 7)]
    df["RATIO_avg"] = df[ratio_cols].mean(axis=1)
    df["RATIO_min"] = df[ratio_cols].min(axis=1)
    return df


def create_credit_utilization_features(df):
    df["LIMIT_usage"] = np.where(
        df["LIMIT_BAL"] > 0,
        (df["BILL_AMT1"] / df["LIMIT_BAL"]).clip(0, 2),
        0,
    )
    return df


def create_interaction_features(df):
    df["PAY_x_LIMIT"] = df["PAY_avg"] * df["LIMIT_BAL"] / 100000
    return df


def log_transform_skewed(df):
    for col in ["LIMIT_BAL"] + BILL_COLS + PAY_AMT_COLS:
        min_val = df[col].min()
        shift = abs(min_val) + 1 if min_val < 0 else 0
        df[f"{col}_log"] = np.log1p(df[col] + shift)
    return df


def encode_categorical(df):
    education_map = {0: 4, 5: 4, 6: 4}
    df["EDUCATION_clean"] = df["EDUCATION"].map(education_map).fillna(df["EDUCATION"]).astype(int)
    marriage_map = {0: 3}
    df["MARRIAGE_clean"] = df["MARRIAGE"].map(marriage_map).fillna(df["MARRIAGE"]).astype(int)
    return df


def build_feature_matrix(df):
    df = df.copy()

    df = create_payment_behaviour_features(df)
    df = create_bill_features(df)
    df = create_payment_amount_features(df)
    df = create_payment_ratio_features(df)
    df = create_credit_utilization_features(df)
    df = create_interaction_features(df)
    df = log_transform_skewed(df)
    df = encode_categorical(df)

    return df


def split_features_target(df, target_col=None):
    target_col = target_col or TARGET_COLUMN
    cols_to_drop = DROP_COLS + [target_col]
    existing_drop = [c for c in cols_to_drop if c in df.columns]
    X = df.drop(columns=existing_drop)
    y = df[target_col]
    return X, y


def get_feature_groups():
    return {
        "original": ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"] + PAY_COLS + BILL_COLS + PAY_AMT_COLS,
        "payment_behaviour": ["PAY_avg", "PAY_max", "PAY_min", "PAY_delinquent_months",
                              "PAY_ever_delinquent", "PAY_severe_delinquency"],
        "bill": ["BILL_total", "BILL_avg", "BILL_max", "BILL_trend"],
        "payment_amount": ["PAYMENT_total", "PAYMENT_avg", "PAYMENT_max"],
        "payment_ratio": [f"RATIO_{i}" for i in range(1, 7)] + ["RATIO_avg", "RATIO_min"],
        "credit_utilization": ["LIMIT_usage"],
        "interaction": ["PAY_x_LIMIT"],
        "log_transformed": ["LIMIT_BAL_log"] + [f"{c}_log" for c in BILL_COLS + PAY_AMT_COLS],
        "encoded": ["EDUCATION_clean", "MARRIAGE_clean"],
    }


if __name__ == "__main__":
    df = load_clean_data()
    print(f"Loaded: {df.shape}")
    df = build_feature_matrix(df)
    X, y = split_features_target(df)
    print(f"Feature matrix: {X.shape}")
    print(f"Features created: {len(X.columns)}")
    print(f"\nFeature groups:")
    for group, cols in get_feature_groups().items():
        existing = [c for c in cols if c in X.columns]
        print(f"  {group}: {len(existing)} features")
