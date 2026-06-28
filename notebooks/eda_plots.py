import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from src.config import PROCESSED_DATA_PATH, REPORT_DIR


sns.set_style("whitegrid")
plt.rcParams.update({"figure.max_open_warning": 0, "font.size": 10})

REPORT_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    df = pd.read_csv(PROCESSED_DATA_PATH)
    print(f"Loaded {len(df)} rows, {len(df.columns)} cols")
    return df


def plot_target_distribution(df):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    counts = df["default_payment"].value_counts()
    colors = ["#2ecc71", "#e74c3c"]
    ax1.bar(["Non-Default (0)", "Default (1)"], counts.values, color=colors)
    ax1.set_ylabel("Count")
    ax1.set_title("Target Distribution")
    for i, v in enumerate(counts.values):
        ax1.text(i, v + 200, str(v), ha="center", fontweight="bold")

    ax2.pie(
        counts.values,
        labels=["Non-Default", "Default"],
        autopct="%1.1f%%",
        colors=colors,
        startangle=90,
        explode=(0, 0.05),
    )
    ax2.set_title(f"Default Rate: {df['default_payment'].mean():.2%}")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "01_target_distribution.png", dpi=150)
    plt.close()
    print("  01_target_distribution.png")


def plot_histograms(df):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    cols = ["LIMIT_BAL", "AGE", "BILL_AMT1", "PAY_AMT1", "PAY_AMT2", "PAY_AMT6"]
    for ax, col in zip(axes.flat, cols):
        ax.hist(df[col], bins=50, color="#3498db", edgecolor="white", alpha=0.8)
        ax.set_title(f"Distribution of {col}")
        ax.set_ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "02_histograms.png", dpi=150)
    plt.close()
    print("  02_histograms.png")


def plot_box_by_default(df):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    cols = ["LIMIT_BAL", "AGE", "BILL_AMT1", "PAY_AMT1", "PAY_AMT2", "PAY_AMT6"]
    for ax, col in zip(axes.flat, cols):
        bp = df.boxplot(column=col, by="default_payment", ax=ax, grid=False, patch_artist=True)
        ax.set_title(f"{col} by Default Status")
        ax.set_xlabel("Default (0=No, 1=Yes)")
        ax.set_ylabel(col)
    plt.suptitle("")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "03_box_by_default.png", dpi=150)
    plt.close()
    print("  03_box_by_default.png")


def plot_default_rate_by_categorical(df):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    categories = {
        "PAY_0": "Repayment Status (Sept)",
        "EDUCATION": "Education Level",
        "SEX": "Gender (1=Male, 2=Female)",
        "MARRIAGE": "Marital Status",
    }
    colors = sns.color_palette("Reds_r", 8)
    for ax, (col, title) in zip(axes.flat, categories.items()):
        rates = df.groupby(col)["default_payment"].mean().sort_values() * 100
        ax.barh(rates.index.astype(str), rates.values, color=colors)
        ax.set_xlabel("Default Rate (%)")
        ax.set_title(f"Default Rate by {title}")
        for i, v in enumerate(rates.values):
            ax.text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "04_default_rate_by_category.png", dpi=150)
    plt.close()
    print("  04_default_rate_by_category.png")


def plot_correlation_heatmap(df):
    corr = df.select_dtypes(include=[np.number]).corr()
    fig, ax = plt.subplots(figsize=(14, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, cmap="RdBu_r", center=0, square=True,
        annot=False, linewidths=0.3, ax=ax, cbar_kws={"shrink": 0.8},
    )
    ax.set_title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "05_correlation_heatmap.png", dpi=150)
    plt.close()
    print("  05_correlation_heatmap.png")


def plot_default_rate_by_age_group(df):
    bins = [18, 25, 35, 45, 55, 65, 100]
    labels = ["18-24", "25-34", "35-44", "45-54", "55-64", "65+"]
    df["age_group"] = pd.cut(df["AGE"], bins=bins, labels=labels, right=False)
    rates = df.groupby("age_group", observed=True)["default_payment"].mean() * 100
    counts = df.groupby("age_group", observed=True)["default_payment"].count()

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(labels, rates.values, color=sns.color_palette("Blues_r", 6))
    ax.set_ylabel("Default Rate (%)")
    ax.set_title("Default Rate by Age Group")
    for bar, rate, count in zip(bars, rates.values, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{rate:.1f}%\n(n={count})", ha="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "06_default_rate_by_age.png", dpi=150)
    plt.close()
    print("  06_default_rate_by_age.png")


def plot_default_rate_by_credit_limit_band(df):
    bins = [0, 50000, 140000, 240000, 2000000]
    labels = ["<50k", "50k-140k", "140k-240k", "240k+"]
    df["limit_band"] = pd.cut(df["LIMIT_BAL"], bins=bins, labels=labels, right=False)
    rates = df.groupby("limit_band", observed=True)["default_payment"].mean() * 100
    counts = df.groupby("limit_band", observed=True)["default_payment"].count()

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(labels, rates.values, color=sns.color_palette("Greens_d", 4))
    ax.set_ylabel("Default Rate (%)")
    ax.set_title("Default Rate by Credit Limit Band")
    for bar, rate, count in zip(bars, rates.values, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{rate:.1f}%\n(n={count})", ha="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "07_default_rate_by_limit.png", dpi=150)
    plt.close()
    print("  07_default_rate_by_limit.png")


def plot_pay_status_distribution(df):
    pay_cols = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, col in zip(axes.flat, pay_cols):
        counts = df[col].value_counts().sort_index()
        colors = ["#27ae60" if i <= 0 else "#e74c3c" for i in counts.index]
        ax.bar(counts.index.astype(str), counts.values, color=colors)
        ax.set_title(f"{col} (Repayment Status)")
        ax.set_xlabel("Status")
        ax.set_ylabel("Count")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "08_pay_status_distribution.png", dpi=150)
    plt.close()
    print("  08_pay_status_distribution.png")


def plot_default_rate_by_delinquency(df):
    df["delinquency"] = df["PAY_0"].map(
        lambda x: "On time" if x <= 0 else ("1 month late" if x == 1 else (
            "2 months late" if x == 2 else "3+ months late"))
    )
    order = ["On time", "1 month late", "2 months late", "3+ months late"]
    rates = df.groupby("delinquency", observed=True)["default_payment"].mean().reindex(order) * 100
    counts = df.groupby("delinquency", observed=True)["default_payment"].count().reindex(order)

    fig, ax = plt.subplots(figsize=(8, 4))
    colors = ["#27ae60", "#f39c12", "#e67e22", "#e74c3c"]
    bars = ax.bar(order, rates.values, color=colors)
    ax.set_ylabel("Default Rate (%)")
    ax.set_title("Default Rate by Delinquency Level (PAY_0)")
    for bar, rate, count in zip(bars, rates.values, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{rate:.1f}%\n(n={count})", ha="center", fontsize=9, fontweight="bold")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "09_default_rate_by_delinquency.png", dpi=150)
    plt.close()
    print("  09_default_rate_by_delinquency.png")


def plot_pairplot_key_features(df):
    key_cols = ["LIMIT_BAL", "AGE", "BILL_AMT1", "PAY_AMT1", "default_payment"]
    sample = df.sample(min(2000, len(df)), random_state=42)
    g = sns.pairplot(sample, vars=key_cols[:-1], hue="default_payment",
                     palette={0: "#2ecc71", 1: "#e74c3c"}, diag_kind="kde", height=2.5)
    g.fig.suptitle("Pairplot of Key Numeric Features", y=1.02)
    plt.savefig(REPORT_DIR / "10_pairplot.png", dpi=150)
    plt.close()
    print("  10_pairplot.png")


def plot_bill_amount_trends(df):
    bill_cols = ["BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6"]
    months = ["Sept", "Aug", "Jul", "Jun", "May", "Apr"]
    fig, ax = plt.subplots(figsize=(8, 4))
    for def_val, color, label in [(0, "#2ecc71", "Non-Default"), (1, "#e74c3c", "Default")]:
        means = df[df["default_payment"] == def_val][bill_cols].mean().values
        ax.plot(months, means, marker="o", color=color, label=label, linewidth=2)
    ax.set_ylabel("Average Bill Amount")
    ax.set_title("Average Bill Amount Trend: Defaulters vs Non-Defaulters")
    ax.legend()
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "11_bill_trend.png", dpi=150)
    plt.close()
    print("  11_bill_trend.png")


def plot_payment_amount_trends(df):
    pay_cols = ["PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"]
    months = ["Sept", "Aug", "Jul", "Jun", "May", "Apr"]
    fig, ax = plt.subplots(figsize=(8, 4))
    for def_val, color, label in [(0, "#2ecc71", "Non-Default"), (1, "#e74c3c", "Default")]:
        means = df[df["default_payment"] == def_val][pay_cols].mean().values
        ax.plot(months, means, marker="s", color=color, label=label, linewidth=2)
    ax.set_ylabel("Average Payment Amount")
    ax.set_title("Average Payment Amount Trend: Defaulters vs Non-Defaulters")
    ax.legend()
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "12_payment_trend.png", dpi=150)
    plt.close()
    print("  12_payment_trend.png")


def run_all():
    print("\n=== Phase 2: EDA Visualisations ===\n")
    df = load_data()
    print(f"\nGenerating 12 visualisations...\n")
    plot_target_distribution(df)
    plot_histograms(df)
    plot_box_by_default(df)
    plot_default_rate_by_categorical(df)
    plot_correlation_heatmap(df)
    plot_default_rate_by_age_group(df)
    plot_default_rate_by_credit_limit_band(df)
    plot_pay_status_distribution(df)
    plot_default_rate_by_delinquency(df)
    plot_pairplot_key_features(df)
    plot_bill_amount_trends(df)
    plot_payment_amount_trends(df)
    print(f"\nAll plots saved to: {REPORT_DIR}")


if __name__ == "__main__":
    run_all()
