"""
train_model.py
Train LogisticRegression, RandomForest, and XGBoost on Telco churn data.
Saves the best model and preprocessor to artifacts/.
Run: python train_model.py
"""

from __future__ import annotations

import json
import os
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

DATA_PATH       = "data/telco_churn.csv"
ARTIFACTS_DIR   = "artifacts"
SEED            = 42


# ── Feature engineering ──────────────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features to improve model performance.

    New columns:
        AvgMonthlyCharge  - TotalCharges / (tenure + 1)
        tenure_group      - Binned tenure (0-12, 13-24, 25-48, 49+)
        has_internet      - 1 if InternetService != "No"
        num_services      - Count of active add-on services
    """
    df = df.copy()

    df["AvgMonthlyCharge"] = df["TotalCharges"] / (df["tenure"] + 1)

    df["tenure_group"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 48, 999],
        labels=["0-12m", "13-24m", "25-48m", "49m+"],
    ).astype(str)

    df["has_internet"] = (df["InternetService"] != "No").astype(int)

    service_cols = [
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies",
    ]
    df["num_services"] = df[service_cols].apply(lambda row: (row == "Yes").sum(), axis=1)

    return df


def encode_features(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, LabelEncoder]]:
    """Label-encode all object columns except customerID and Churn.

    Returns:
        (encoded_df, encoders_dict)
    """
    encoders: dict[str, LabelEncoder] = {}
    df = df.copy()
    for col in df.select_dtypes(include="object").columns:
        if col in ("customerID", "Churn"):
            continue
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le
    return df, encoders


def load_and_prepare(path: str) -> tuple[pd.DataFrame, pd.Series, list[str], dict]:
    """Full data prep pipeline.

    Returns:
        X, y, feature_names, encoders
    """
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)

    df = engineer_features(df)
    df, encoders = encode_features(df)

    target_le = LabelEncoder()
    y = pd.Series(target_le.fit_transform(df["Churn"]), name="Churn")
    encoders["Churn"] = target_le

    drop_cols = ["customerID", "Churn"]
    X = df.drop(columns=drop_cols)

    return X, y, X.columns.tolist(), encoders


# ── Training ──────────────────────────────────────────────────────────────────
def train_and_evaluate(X_train, X_test, y_train, y_test) -> list[dict]:
    """Train 3 models and return their evaluation metrics."""
    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=SEED, class_weight="balanced")),
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=10, random_state=SEED,
            class_weight="balanced", n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            use_label_encoder=False, eval_metric="logloss",
            random_state=SEED, n_jobs=-1,
        ),
    }

    results = []
    trained = {}

    for name, model in models.items():
        print(f"  Training {name}...", end=" ", flush=True)
        model.fit(X_train, y_train)
        y_pred  = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        metrics = {
            "model":    name,
            "accuracy": round(accuracy_score(y_test, y_pred), 4),
            "f1":       round(f1_score(y_test, y_pred), 4),
            "roc_auc":  round(roc_auc_score(y_test, y_proba), 4),
        }
        print(f"AUC={metrics['roc_auc']:.4f}")
        results.append(metrics)
        trained[name] = model

    # Save all models
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    for name, model in trained.items():
        fname = name.lower().replace(" ", "_") + ".joblib"
        joblib.dump(model, os.path.join(ARTIFACTS_DIR, fname))

    # Save best model separately
    best = max(results, key=lambda r: r["roc_auc"])
    best_model = trained[best["model"]]
    joblib.dump(best_model, os.path.join(ARTIFACTS_DIR, "best_model.joblib"))
    print(f"\n  Best model: {best['model']} (AUC={best['roc_auc']})")

    return results


if __name__ == "__main__":
    print("=" * 50)
    print("  Customer Churn Model Training")
    print("=" * 50)

    print("\nLoading data...")
    X, y, feature_names, encoders = load_and_prepare(DATA_PATH)
    print(f"  Features: {len(feature_names)}  |  Rows: {len(X):,}  |  Churn rate: {y.mean():.1%}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )

    print(f"\nTraining on {len(X_train):,} rows, testing on {len(X_test):,} rows...")
    results = train_and_evaluate(X_train, X_test, y_train, y_test)

    # Save metadata
    metadata = {
        "feature_names": feature_names,
        "results":       results,
        "test_size":     len(X_test),
        "train_size":    len(X_train),
    }
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    with open(os.path.join(ARTIFACTS_DIR, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    joblib.dump(encoders, os.path.join(ARTIFACTS_DIR, "encoders.joblib"))

    print("\nAll artifacts saved to artifacts/")
    print("=" * 50)
    print("\nModel Comparison:")
    print(f"{'Model':<22} {'Accuracy':>10} {'F1':>10} {'ROC-AUC':>10}")
    print("-" * 54)
    for r in sorted(results, key=lambda x: x["roc_auc"], reverse=True):
        print(f"{r['model']:<22} {r['accuracy']:>10.4f} {r['f1']:>10.4f} {r['roc_auc']:>10.4f}")
