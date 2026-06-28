import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve, classification_report, confusion_matrix
from scipy.stats import ks_2samp

from src.config import (
    FEATURE_MATRIX_PATH, LR_MODEL_PATH, XGB_MODEL_PATH, REPORT_DIR,
    TARGET_COLUMN, RANDOM_STATE, TEST_SIZE, MODEL_DIR,
)
from sklearn.model_selection import train_test_split

REPORT_DIR.mkdir(parents=True, exist_ok=True)


def load_data_and_models():
    df = pd.read_csv(FEATURE_MATRIX_PATH)
    X = df.drop(columns=[TARGET_COLUMN, "ID"], errors="ignore")
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y,
    )

    lr_model = joblib.load(LR_MODEL_PATH)
    lr_scaler = joblib.load(MODEL_DIR / "lr_scaler.joblib")
    xgb_model = joblib.load(XGB_MODEL_PATH)

    return X_train, X_test, y_train, y_test, lr_model, lr_scaler, xgb_model


def compute_metrics(y_true, y_prob, y_pred, model_name):
    auc = roc_auc_score(y_true, y_prob)
    gini = 2 * auc - 1

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    ks = max(tpr - fpr)
    ks_stat, ks_pvalue = ks_2samp(y_prob[y_true == 1], y_prob[y_true == 0])

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    return {
        "Model": model_name,
        "AUC": round(auc, 4),
        "Gini": round(gini, 4),
        "KS": round(ks, 4),
        "KS_pvalue": f"{ks_pvalue:.2e}",
        "Precision_0": round(tn / (tn + fn), 4),
        "Precision_1": round(tp / (tp + fp), 4),
        "Recall_0": round(tn / (tn + fp), 4),
        "Recall_1": round(tp / (tp + fn), 4),
        "F1_1": round(2 * tp / (2 * tp + fp + fn), 4),
    }


def compute_psi(expected, actual, bins=10):
    expected = np.clip(expected, 1e-10, None)
    actual = np.clip(actual, 1e-10, None)
    expected_pct = np.histogram(expected, bins=bins, range=(0, 1))[0] / len(expected)
    actual_pct = np.histogram(actual, bins=bins, range=(0, 1))[0] / len(actual)
    expected_pct = np.clip(expected_pct, 1e-10, None)
    actual_pct = np.clip(actual_pct, 1e-10, None)
    psi = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    return round(psi, 4)


def plot_roc_curve(y_test, lr_prob, xgb_prob, save_path=None):
    fig, ax = plt.subplots(figsize=(7, 6))
    for probs, name, color in [
        (lr_prob, "Logistic Regression", "#3498db"),
        (xgb_prob, "XGBoost", "#e74c3c"),
    ]:
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc = roc_auc_score(y_test, probs)
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{name} (AUC={auc:.4f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC=0.5)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve Comparison")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.close()


def plot_ks_statistic(y_test, lr_prob, xgb_prob, save_path=None):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, probs, name, color in [
        (axes[0], lr_prob, "Logistic Regression", "#3498db"),
        (axes[1], xgb_prob, "XGBoost", "#e74c3c"),
    ]:
        fpr, tpr, thresholds = roc_curve(y_test, probs)
        ks = max(tpr - fpr)
        ks_threshold = thresholds[np.argmax(tpr - fpr)]
        ax.plot(np.linspace(0, 1, len(tpr)), tpr, label=f"TPR (Defaulters)", color="green")
        ax.plot(np.linspace(0, 1, len(fpr)), fpr, label=f"FPR (Non-Defaulters)", color="red")
        ax.axvline(x=np.argmax(tpr - fpr) / len(tpr), color="gray", linestyle="--",
                   label=f"KS={ks:.4f} @ threshold={ks_threshold:.2f}")
        ax.set_xlabel("Population Proportion")
        ax.set_ylabel("Rate")
        ax.set_title(f"{name} — KS={ks:.4f}")
        ax.legend(fontsize=8)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.close()


def run_shap_explainability(xgb_model, X_test, y_test, save_dir):
    import shap

    shap_dir = save_dir / "shap_plots"
    shap_dir.mkdir(parents=True, exist_ok=True)

    print("\n--- SHAP Explainability ---")
    X_sample = X_test.sample(min(500, len(X_test)), random_state=RANDOM_STATE)

    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer(X_sample)

    if isinstance(shap_values, list):
        shap_array = shap_values[1]
    else:
        shap_array = shap_values.values

    shap.summary_plot(shap_array, X_sample, show=False, max_display=15)
    plt.tight_layout()
    plt.savefig(shap_dir / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved summary plot: {shap_dir / 'shap_summary.png'}")

    shap_values_single = shap_values[0] if not isinstance(shap_values, list) else shap_values[1][0]
    shap.plots.waterfall(shap_values_single, show=False, max_display=10)
    fig = plt.gcf()
    fig.set_size_inches(9, 5)
    plt.tight_layout()
    plt.savefig(shap_dir / "waterfall_example.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved waterfall: {shap_dir / 'waterfall_example.png'}")

    return shap_dir


def run_evaluation():
    print("=== Phase 5: Model Evaluation & Explainability ===\n")

    X_train, X_test, y_train, y_test, lr_model, lr_scaler, xgb_model = load_data_and_models()
    print(f"Test set: {X_test.shape}")

    numeric_cols = X_test.select_dtypes(include=[np.number]).columns
    X_test_lr = X_test.copy()
    X_test_lr[numeric_cols] = lr_scaler.transform(X_test[numeric_cols])

    lr_prob = lr_model.predict_proba(X_test_lr)[:, 1]
    lr_pred = lr_model.predict(X_test_lr)
    xgb_prob = xgb_model.predict_proba(X_test)[:, 1]
    xgb_pred = xgb_model.predict(X_test)

    lr_metrics = compute_metrics(y_test, lr_prob, lr_pred, "Logistic Regression")
    xgb_metrics = compute_metrics(y_test, xgb_prob, xgb_pred, "XGBoost")

    metrics_df = pd.DataFrame([lr_metrics, xgb_metrics])
    metrics_path = REPORT_DIR / "model_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)
    print(f"Saved metrics: {metrics_path}")
    print(metrics_df.to_string(index=False))

    psi = compute_psi(lr_prob, xgb_prob)
    print(f"\nPSI (LR vs XGBoost prediction drift): {psi}")
    print(f"  PSI < 0.1 -> stable, 0.1-0.25 -> moderate shift, >0.25 -> significant shift")

    plot_roc_curve(y_test, lr_prob, xgb_prob, save_path=REPORT_DIR / "14_roc_curve.png")
    print(f"Saved ROC curve: reports/14_roc_curve.png")

    plot_ks_statistic(y_test, lr_prob, xgb_prob, save_path=REPORT_DIR / "15_ks_statistic.png")
    print(f"Saved KS plot: reports/15_ks_statistic.png")

    shap_dir = run_shap_explainability(xgb_model, X_test, y_test, REPORT_DIR)

    print("\n=== Phase 5 Complete ===")

    return metrics_df


if __name__ == "__main__":
    run_evaluation()
