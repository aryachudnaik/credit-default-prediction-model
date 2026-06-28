import pandas as pd

from src.config import PROCESSED_DATA_PATH, PROCESSED_DATA_DIR, TARGET_COLUMN
from src.features import build_feature_matrix, split_features_target, get_feature_groups
from src.woe_iv import run_woe_iv


def main():
    print("=== Phase 3: Feature Engineering & WoE/IV ===\n")

    df = pd.read_csv(PROCESSED_DATA_PATH)
    print(f"Loaded clean data: {df.shape}")

    df_feat = build_feature_matrix(df)
    X, y = split_features_target(df_feat)

    print(f"\nFeature matrix shape: {X.shape}")
    print(f"Total engineered features: {len(X.columns)}")

    print("\nFeature groups:")
    for group, cols in get_feature_groups().items():
        existing = [c for c in cols if c in X.columns]
        print(f"  {group}: {len(existing)} features")

    engineered_path = PROCESSED_DATA_DIR / "feature_matrix.csv"
    feature_df = X.copy()
    feature_df[TARGET_COLUMN] = y.values
    feature_df.to_csv(engineered_path, index=False)
    print(f"\nSaved feature matrix: {engineered_path}")

    results_df = run_woe_iv(X, y)

    print(f"\n=== Top 10 Features by IV ===")
    if not results_df.empty:
        for _, row in results_df.head(10).iterrows():
            print(f"  {row['feature']}: IV={row['iv']:.4f} ({row['predictive_power']})")

    print("\n=== Phase 3 Complete ===")


if __name__ == "__main__":
    main()
