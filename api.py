"""
FastAPI serving layer for fraud detection model.
Returns prediction, fraud probability, and SHAP explanation for every call —
required for regulatory explainability in financial services.
"""

import joblib
import numpy as np
import shap
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(
    title="Fraud Detection API",
    description="Real-time transaction fraud scoring with SHAP explainability.",
    version="1.0.0",
)

MODEL_PATH = "models/fraud_model.pkl"
EXPLAINER_PATH = "models/shap_explainer.pkl"

try:
    pipeline = joblib.load(MODEL_PATH)
    explainer = joblib.load(EXPLAINER_PATH)
    scaler = pipeline.named_steps["scaler"]
    model = pipeline.named_steps["model"]
    MODEL_LOADED = True
except FileNotFoundError:
    MODEL_LOADED = False

FEATURES = [
    "transaction_amount", "hour_of_day", "days_since_last_transaction",
    "merchant_category_code", "card_present", "international_transaction",
    "velocity_last_1h", "velocity_last_24h", "distance_from_home_km",
    "failed_attempts_last_30d",
]


class Transaction(BaseModel):
    transaction_amount: float = Field(..., gt=0, description="Transaction amount in EUR")
    hour_of_day: int = Field(..., ge=0, le=23)
    days_since_last_transaction: float = Field(..., ge=0)
    merchant_category_code: int = Field(..., ge=1000, le=9999)
    card_present: int = Field(..., ge=0, le=1)
    international_transaction: int = Field(..., ge=0, le=1)
    velocity_last_1h: int = Field(..., ge=0, description="Number of transactions in last 1 hour")
    velocity_last_24h: int = Field(..., ge=0, description="Number of transactions in last 24 hours")
    distance_from_home_km: float = Field(..., ge=0)
    failed_attempts_last_30d: int = Field(..., ge=0)


class FraudPrediction(BaseModel):
    is_fraud: bool
    fraud_probability: float
    risk_level: str
    explanation: dict[str, float]


def get_risk_level(prob: float) -> str:
    if prob >= 0.8:
        return "HIGH"
    if prob >= 0.4:
        return "MEDIUM"
    return "LOW"


@app.post("/predict", response_model=FraudPrediction)
async def predict(transaction: Transaction):
    if not MODEL_LOADED:
        raise HTTPException(status_code=503, detail="Model not loaded. Run train.py first.")

    x = np.array([[getattr(transaction, f) for f in FEATURES]])
    fraud_prob = float(pipeline.predict_proba(x)[0][1])
    is_fraud = fraud_prob >= 0.5

    # SHAP explanation for this transaction
    x_scaled = scaler.transform(x)
    shap_vals = explainer.shap_values(x_scaled)[0]
    explanation = {feat: round(float(val), 4) for feat, val in zip(FEATURES, shap_vals)}
    top_factors = dict(sorted(explanation.items(), key=lambda kv: abs(kv[1]), reverse=True)[:5])

    return FraudPrediction(
        is_fraud=is_fraud,
        fraud_probability=round(fraud_prob, 4),
        risk_level=get_risk_level(fraud_prob),
        explanation=top_factors,
    )


@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": MODEL_LOADED}
