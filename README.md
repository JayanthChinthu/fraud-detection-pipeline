# Fraud Detection Pipeline

An end-to-end ML pipeline for real-time transaction fraud detection with SHAP explainability — built to meet financial services regulatory requirements (explainability is mandatory under EU AI Act high-risk classification).

## Architecture

```
Raw Transactions
      │
Feature Engineering (velocity, distance, time patterns)
      │
SMOTE Oversampling (fraud rate ~0.5% → balance classes)
      │
StandardScaler → XGBoost Classifier
      │
  ┌───┴───────────────────────┐
  │                           │
Fraud Score (0–1)       SHAP Values
  │                     (per-feature contribution)
Risk Level               Top 5 Factors
(LOW / MEDIUM / HIGH)    for regulatory audit trail
  │
FastAPI  ←  real-time scoring endpoint
  │
MLflow   ←  experiment tracking, model registry
```

## Why SHAP?

Under the **EU AI Act**, fraud detection models are classified as **high-risk AI systems**, requiring explainability for every decision. SHAP (SHapley Additive exPlanations) provides consistent, mathematically grounded feature attributions — both for model debugging and for customer/regulator-facing explanations.

## Features

- XGBoost classifier tuned on imbalanced data
- SMOTE oversampling — preserves minority class patterns without naively duplicating
- SHAP explanation on every prediction (not just global feature importance)
- Risk tiering: LOW / MEDIUM / HIGH
- MLflow experiment tracking (ROC-AUC, PR-AUC, artifacts)
- FastAPI REST endpoint with Pydantic validation

## Key Metrics (synthetic data)

| Metric | Score |
|--------|-------|
| ROC-AUC | ~0.97 |
| PR-AUC (Avg. Precision) | ~0.85 |

> PR-AUC is the primary metric for fraud — ROC-AUC is optimistic under high class imbalance.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

**Train**
```bash
python train.py
# Outputs: models/fraud_model.pkl, models/shap_explainer.pkl, shap_summary.png
# MLflow UI: mlflow ui → http://localhost:5000
```

**Serve**
```bash
uvicorn api:app --reload
```

**Predict**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_amount": 2500.00,
    "hour_of_day": 3,
    "days_since_last_transaction": 0.1,
    "merchant_category_code": 5411,
    "card_present": 0,
    "international_transaction": 1,
    "velocity_last_1h": 8,
    "velocity_last_24h": 20,
    "distance_from_home_km": 450.0,
    "failed_attempts_last_30d": 3
  }'
```

**Response:**
```json
{
  "is_fraud": true,
  "fraud_probability": 0.923,
  "risk_level": "HIGH",
  "explanation": {
    "velocity_last_1h": 0.412,
    "distance_from_home_km": 0.318,
    "international_transaction": 0.201,
    "hour_of_day": 0.189,
    "failed_attempts_last_30d": 0.143
  }
}
```

## Stack

- **XGBoost** — gradient boosted trees for tabular fraud data
- **imbalanced-learn** — SMOTE oversampling
- **SHAP** — per-prediction explainability
- **MLflow** — experiment tracking & model registry
- **FastAPI** — real-time serving with Pydantic validation
