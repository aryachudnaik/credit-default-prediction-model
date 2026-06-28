import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

from src.config import (
    FEATURE_MATRIX_PATH, LR_MODEL_PATH, XGB_MODEL_PATH,
    MODEL_COMPARISON_PATH, TARGET_COLUMN, RANDOM_STATE, TEST_SIZE,
)


def load_feature_matrix(path=None):
    df = pd.read_csv(path or FEATURE_MATRIX_PATH)
    return df


def split_data(df):
    X = df.drop(columns=[TARGET_COLUMN, "ID"], errors="ignore")
    y = df[TARGET_COLUMN]
    return train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y,
    )


def apply_smote(X_train, y_train):
    print(f"Before SMOTE: {y_train.value_counts().to_dict()}")
    sm = SMOTE(random_state=RANDOM_STATE)
    X_res, y_res = sm.fit_resample(X_train, y_train)
    print(f"After SMOTE: {pd.Series(y_res).value_counts().to_dict()}")
    return X_res, y_res


def train_logistic_regression(X_train, y_train, X_test, y_test):
    print("\n--- Logistic Regression ---")

    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    numeric_cols = X_train.select_dtypes(include=[np.number]).columns
    scaler = StandardScaler()
    X_train_scaled[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
    X_test_scaled[numeric_cols] = scaler.transform(X_test[numeric_cols])

    lr = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        solver="saga",
        n_jobs=-1,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(lr, X_train_scaled, y_train, cv=cv, scoring="roc_auc")
    print(f"CV AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

    lr.fit(X_train_scaled, y_train)
    y_prob = lr.predict_proba(X_test_scaled)[:, 1]
    y_pred = lr.predict(X_test_scaled)
    auc = roc_auc_score(y_test, y_prob)

    coeff_df = pd.DataFrame({
        "Feature": X_train.columns,
        "Coefficient": lr.coef_[0],
    }).sort_values("Coefficient", ascending=False)

    print(f"Test AUC: {auc:.4f}")
    print(classification_report(y_test, y_pred, digits=4))

    return lr, scaler, auc, coeff_df


def train_xgboost(X_train, y_train, X_test, y_test):
    print("\n--- XGBoost ---")

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    print(f"scale_pos_weight: {scale_pos_weight:.2f}")

    xgb = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="auc",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=0,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(xgb, X_train, y_train, cv=cv, scoring="roc_auc")
    print(f"CV AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

    xgb.fit(X_train, y_train)
    y_prob = xgb.predict_proba(X_test)[:, 1]
    y_pred = xgb.predict(X_test)
    auc = roc_auc_score(y_test, y_prob)

    print(f"Test AUC: {auc:.4f}")
    print(classification_report(y_test, y_pred, digits=4))

    return xgb, auc


def train_all():
    df = load_feature_matrix()
    X_train, X_test, y_train, y_test = split_data(df)

    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"Train default rate: {y_train.mean():.2%}")
    print(f"Test default rate: {y_test.mean():.2%}")

    lr_model, scaler, lr_auc, coeff = train_logistic_regression(X_train, y_train, X_test, y_test)

    xgb_model, xgb_auc = train_xgboost(X_train, y_train, X_test, y_test)

    print(f"\n=== Comparison ===")
    print(f"  Logistic Regression AUC: {lr_auc:.4f}")
    print(f"  XGBoost AUC:             {xgb_auc:.4f}")
    print(f"  Difference:              {abs(lr_auc - xgb_auc):.4f}")

    comparison = pd.DataFrame({
        "Model": ["Logistic Regression", "XGBoost"],
        "Test_AUC": [lr_auc, xgb_auc],
        "Gini": [2 * lr_auc - 1, 2 * xgb_auc - 1],
    })
    comparison.to_csv(MODEL_COMPARISON_PATH, index=False)
    print(f"\nSaved model comparison: {MODEL_COMPARISON_PATH}")

    joblib.dump(lr_model, LR_MODEL_PATH)
    joblib.dump(scaler, LR_MODEL_PATH.parent / "lr_scaler.joblib")
    joblib.dump(xgb_model, XGB_MODEL_PATH)
    print(f"Saved LR model: {LR_MODEL_PATH}")
    print(f"Saved XGBoost model: {XGB_MODEL_PATH}")

    coeff_path = LR_MODEL_PATH.parent / "lr_coefficients.csv"
    coeff.to_csv(coeff_path, index=False)
    print(f"Saved LR coefficients: {coeff_path}")

    return lr_auc, xgb_auc


if __name__ == "__main__":
    train_all()
