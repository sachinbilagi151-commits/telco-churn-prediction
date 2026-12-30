from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Telco-Customer-Churn.csv"
MODEL_PATH = BASE_DIR / "telco-churn.joblib"

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = ["Contract"]


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    required = set(NUMERIC + CATEGORICAL + ["Churn"])
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"].astype(str).str.strip().replace("", np.nan),
        errors="coerce",
    )
    df = df.dropna(subset=["Churn"]).copy()

    X = df[NUMERIC + CATEGORICAL]
    y = df["Churn"].map({"No": 0, "Yes": 1})
    if y.isna().any():
        raise ValueError("Unexpected values found in target column 'Churn'.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    numeric_pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    preprocess = ColumnTransformer(
        [
            ("numeric", numeric_pipeline, NUMERIC),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL,
            ),
        ]
    )
    model = Pipeline(
        [
            ("preprocess", preprocess),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)

    print(f"Dataset shape: {df.shape}")
    print(f"Train/test rows: {len(X_train)}/{len(X_test)}")
    print(f"Accuracy:  {accuracy_score(y_test, predicted):.4f}")
    print(f"Precision: {precision_score(y_test, predicted, zero_division=0):.4f}")
    print(f"Recall:    {recall_score(y_test, predicted, zero_division=0):.4f}")
    print(f"F1:        {f1_score(y_test, predicted, zero_division=0):.4f}")
    print("Confusion matrix (actual rows, predicted columns; No, Yes):")
    print(confusion_matrix(y_test, predicted, labels=[0, 1]))

    joblib.dump(model, MODEL_PATH)
    print(f"Saved model: {MODEL_PATH}")


if __name__ == "__main__":
    main()
