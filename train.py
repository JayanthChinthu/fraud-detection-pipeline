"""
Fraud detection training pipeline using XGBoost with:
- SMOTE oversampling for class imbalance (fraud is rare, ~0.1% of transactions)
- MLflow experiment tracking
- SHAP explainability
"""

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import shap
import joblib
import os
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, roc_auc_score, average_precision_score,
    confusion_matrix,
)
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from xgboost import XGBClassifier

RANDOM_STATE = 42
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)


def generate_synthetic_data(n_samples: int = 50_000) -> pd.DataFrame:
    """
    Synthetic transaction dataset mimicking credit card fraud patterns.
    In production: replace with actual transaction data from data warehouse.
    Features inspired by the IEEE-CIS Fraud Detection dataset structure.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    n_fraud = int(n_samples * 0.005)  # 0.5% fraud rate
    n_legit = n_samples - n_fraud

    legit = pd.DataFrame({
        "transaction_amount": rng.lognormal(3.5, 1.2, n_legit),
        "hour_of_day": rng.integers(0, 24, n_legit),
        "days_since_last_transaction": rng.exponential(2, n_legit),
        "merchant_category_code": rng.integers(1000, 9999, n_legit),
        "card_present": rng.choice([0, 1], n_legit, p=[0.15, 0.85]),
        "international_transaction": rng.choice([0, 1], n_legit, p=[0.92, 0.08]),
        "velocity_last_1h": rng.poisson(1.2, n_legit),
        "velocity_last_24h": rng.poisson(5.0, n_legit),
        "distance_from_home_km": rng.exponential(20, n_legit),
        "failed_attempts_last_30d": rng.poisson(0.1, n_legit),
        "is_fraud": 0,
    })

    fraud = pd.DataFrame({
        "transaction_amount": rng.lognormal(5.0, 1.5, n_fraud),
        "hour_of_day": rng.choice(list(range(0, 6)) + list(range(22, 24)), n_fraud),
        "days_since_last_transaction": rng.exponential(0.3, n_fraud),
        "merchant_category_code": rng.integers(1000, 9999, n_fraud),
        "card_present": rng.choice([0, 1], n_fraud, p=[0.70, 0.30]),
        "international_transaction": rng.choice([0, 1], n_fraud, p=[0.40, 0.60]),
        "velocity_last_1h": rng.poisson(6.0, n_fraud),
        "velocity_last_24h": rng.poisson(15.0, n_fraud),
        "distance_from_home_km": rng.exponential(300, n_fraud),
        "failed_attempts_last_30d": rng.poisson(2.5, n_fraud),
        "is_fraud": 1,
    })

    df = pd.concat([legit, fraud]).sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    return df


FEATURES = [
    "transaction_amount", "hour_of_day", "days_since_last_transaction",
    "merchant_category_code", "card_present", "international_transaction",
    "velocity_last_1h", "velocity_last_24h", "distance_from_home_km",
    "failed_attempts_last_30d",
]


def train():
    mlflow.set_experiment("fraud-detection")

    df = generate_synthetic_data()
    X, y = df[FEATURES], df["is_fraud"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    with mlflow.start_run(run_name="xgboost-smote"):
        params = {
            "n_estimators": 300,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "scale_pos_weight": 1,  # SMOTE handles imbalance
            "eval_metric": "aucpr",
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
        }
        mlflow.log_params(params)

        pipeline = ImbPipeline([
            ("smote", SMOTE(random_state=RANDOM_STATE, k_neighbors=5)),
            ("scaler", StandardScaler()),
            ("model", XGBClassifier(**params)),
        ])

        pipeline.fit(X_train, y_train)

        y_prob = pipeline.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        roc_auc = roc_auc_score(y_test, y_prob)
        avg_precision = average_precision_score(y_test, y_prob)

        mlflow.log_metrics({"roc_auc": roc_auc, "avg_precision": avg_precision})
        mlflow.sklearn.log_model(pipeline, "fraud_model")

        print(f"\nROC-AUC: {roc_auc:.4f}")
        print(f"Average Precision (PR-AUC): {avg_precision:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=["Legit", "Fraud"]))

        # SHAP explainability
        xgb_model = pipeline.named_steps["model"]
        scaler = pipeline.named_steps["scaler"]
        X_test_scaled = scaler.transform(X_test)
        explainer = shap.TreeExplainer(xgb_model)
        shap_values = explainer.shap_values(X_test_scaled[:500])

        shap.summary_plot(shap_values, X_test.iloc[:500], feature_names=FEATURES, show=False)
        import matplotlib.pyplot as plt
        plt.tight_layout()
        plt.savefig("shap_summary.png", dpi=150, bbox_inches="tight")
        mlflow.log_artifact("shap_summary.png")
        print("SHAP summary plot saved.")

        joblib.dump(pipeline, f"{MODEL_DIR}/fraud_model.pkl")
        joblib.dump(explainer, f"{MODEL_DIR}/shap_explainer.pkl")
        print(f"Model saved to {MODEL_DIR}/")


if __name__ == "__main__":
    train()
