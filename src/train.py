import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import MODEL_DIR, MODEL_PATH, RAW_DATA_PATH, RANDOM_STATE
from src.data import build_preprocessor, load_dataset, make_train_test_split, split_features_target
from src.evaluate import evaluate_classifier


def train():
    data = load_dataset(RAW_DATA_PATH)
    X, y = split_features_target(data)
    X_train, X_test, y_train, y_test = make_train_test_split(X, y)

    model = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(X_train)),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    model.fit(X_train, y_train)
    metrics = evaluate_classifier(model, X_test, y_test)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    print(f"Saved model to {MODEL_PATH}")
    print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
    print(metrics["classification_report"])
    print(f"Confusion matrix: {metrics['confusion_matrix']}")


if __name__ == "__main__":
    train()
