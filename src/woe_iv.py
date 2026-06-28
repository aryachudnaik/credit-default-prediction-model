import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

from src.config import PROCESSED_DATA_PATH, REPORT_DIR, TARGET_COLUMN, RANDOM_STATE
from src.features import build_feature_matrix, split_features_target


def compute_woe_iv_manual(X, y, feature, n_bins=10):
    data = pd.DataFrame({"feature": X[feature], "target": y})
    data = data.dropna()

    if data["feature"].nunique() <= 5:
        data["bin"] = data["feature"]
    else:
        try:
            data["bin"] = pd.qcut(data["feature"], q=min(n_bins, data["feature"].nunique()),
                                  duplicates="drop", labels=False)
        except (ValueError, IndexError):
            data["bin"] = pd.cut(data["feature"], bins=min(n_bins, data["feature"].nunique()),
                                 labels=False)

    total_good = (data["target"] == 0).sum()
    total_bad = (data["target"] == 1).sum()

    if total_good == 0 or total_bad == 0:
        return None

    grouped = data.groupby("bin", observed=True)["target"].agg(["count", "sum"])
    grouped.columns = ["count", "bad"]
    grouped["good"] = grouped["count"] - grouped["bad"]
    grouped["pct_good"] = grouped["good"] / total_good
    grouped["pct_bad"] = grouped["bad"] / total_bad

    epsilon = 1e-10
    grouped["WoE"] = np.log(
        (grouped["pct_good"] + epsilon) / (grouped["pct_bad"] + epsilon)
    )
    grouped["IV_contrib"] = (grouped["pct_good"] - grouped["pct_bad"]) * grouped["WoE"]
    iv = grouped["IV_contrib"].sum()

    return {
        "feature": feature,
        "iv": round(iv, 4),
        "n_bins": len(grouped),
    }


def compute_all_woe_iv(X, y, n_bins=10):
    results = []
    for col in X.columns:
        try:
            result = compute_woe_iv_manual(X, y, col, n_bins=n_bins)
            if result is not None and result["iv"] >= 0:
                results.append(result)
        except Exception:
            pass

    results_df = pd.DataFrame(results)
    if not results_df.empty:
        results_df = results_df.sort_values("iv", ascending=False).reset_index(drop=True)
    return results_df


def classify_iv(iv):
    if iv < 0.02:
        return "Useless"
    elif iv < 0.1:
        return "Weak"
    elif iv < 0.3:
        return "Medium"
    elif iv < 0.5:
        return "Strong"
    else:
        return "Suspicious (leakage?)"


def plot_top_woe(results_df, top_n=15, save_path=None):
    top = results_df.head(top_n)

    fig, axes = plt.subplots(1, 2, figsize=(14, max(6, top_n * 0.35)))

    colors = ["#27ae60" if v >= 0 else "#e74c3c" for v in top["iv"]]
    axes[0].barh(range(len(top)), top["iv"].values, color=colors)
    axes[0].set_yticks(range(len(top)))
    axes[0].set_yticklabels(top["feature"].values)
    axes[0].set_xlabel("Information Value (IV)")
    axes[0].set_title("Top Features by IV")
    axes[0].axvline(0.02, color="gray", linestyle="--", alpha=0.5, label="Useless")
    axes[0].axvline(0.1, color="orange", linestyle="--", alpha=0.5, label="Weak")
    axes[0].axvline(0.3, color="red", linestyle="--", alpha=0.5, label="Medium")
    axes[0].legend(fontsize=7)

    for i, (_, row) in enumerate(top.iterrows()):
        axes[0].text(row["iv"] + 0.005, i, f"{row['iv']:.4f}", va="center", fontsize=8)

    iv_labels = top["feature"].head(10).tolist()
    iv_values = top["iv"].head(10).tolist()
    classifications = [classify_iv(v) for v in iv_values]

    axes[1].axis("off")
    table_data = list(zip(iv_labels, [f"{v:.4f}" for v in iv_values], classifications))
    table = axes[1].table(
        cellText=table_data,
        colLabels=["Feature", "IV", "Predictive Power"],
        cellLoc="left",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.5)
    axes[1].set_title("IV Classification", fontsize=11)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def run_woe_iv(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y,
    )

    print(f"Training samples: {len(X_train)}")
    print(f"Features: {len(X_train.columns)}")

    print("\nComputing WoE / IV for all features...")
    results_df = compute_all_woe_iv(X_train, y_train)

    if results_df.empty:
        print("No WoE/IV results computed.")
        return results_df

    results_df["predictive_power"] = results_df["iv"].apply(classify_iv)

    print(f"\n=== WoE / IV Results ===")
    display_cols = ["feature", "iv", "n_bins", "predictive_power"]
    print(results_df[display_cols].to_string(index=False))

    iv_dist = results_df["predictive_power"].value_counts()
    print(f"\nIV Distribution:")
    for cat in ["Suspicious (leakage?)", "Strong", "Medium", "Weak", "Useless"]:
        if cat in iv_dist.index:
            print(f"  {cat}: {iv_dist[cat]}")

    report_path = REPORT_DIR / "woe_iv_report.csv"
    results_df[["feature", "iv", "n_bins", "predictive_power"]].to_csv(report_path, index=False)
    print(f"\nSaved IV report: {report_path}")

    plot_path = REPORT_DIR / "13_woe_iv_top_features.png"
    plot_top_woe(results_df, top_n=15, save_path=plot_path)
    print(f"Saved WoE/IV plot: {plot_path}")

    return results_df


if __name__ == "__main__":
    df = pd.read_csv(PROCESSED_DATA_PATH)
    df = build_feature_matrix(df)
    X, y = split_features_target(df)
    run_woe_iv(X, y)
