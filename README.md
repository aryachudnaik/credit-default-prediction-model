# Credit Default Prediction Model

Machine learning project for predicting whether a customer is likely to default on credit obligations.

## Project Goals

- Build a reproducible credit default prediction pipeline.
- Compare baseline and stronger classification models.
- Track model metrics such as ROC-AUC, precision, recall, F1-score, and confusion matrix.
- Keep the code modular enough for later API or dashboard deployment.

## Project Structure

```text
credit-default-prediction-model/
├── data/
│   ├── raw/              # Original datasets, not committed
│   └── processed/        # Cleaned feature tables, not committed
├── models/               # Trained model artifacts, not committed
├── notebooks/            # Exploration and experiments
├── reports/              # Metrics, plots, and analysis outputs
├── src/
│   ├── config.py         # Shared paths and settings
│   ├── data.py           # Data loading and preprocessing
│   ├── train.py          # Training entry point
│   └── evaluate.py       # Evaluation helpers
├── requirements.txt
└── README.md
```

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Expected Dataset Format

Place the source CSV at:

```text
data/raw/credit_default.csv
```

The target column should be named:

```text
default
```

Use `1` for default and `0` for non-default. If your dataset uses a different target column, update `TARGET_COLUMN` in `src/config.py`.

## Train A Baseline Model

```powershell
python -m src.train
```

The script trains a baseline logistic regression model and saves it to `models/credit_default_model.joblib`.

## Next Work

- Add exploratory data analysis notebook.
- Add feature engineering for credit utilization, income bands, repayment history, and debt ratio.
- Compare logistic regression, random forest, gradient boosting, and XGBoost/LightGBM if needed.
- Add model explainability using SHAP or permutation importance.
- Add a small prediction API after the model is stable.
