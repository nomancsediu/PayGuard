"""FastAPI app for PaySim fraud detection.

Loads the downloaded artifacts from ``models/``:
- final_model_xgb.joblib (tuned XGBoost)
- minmaxscaler.joblib, onehotencoder.joblib (fitted on temp data)
- artifact_info.joblib (threshold, feature lists)

The ColumnTransformer pickle from Kaggle (sklearn 1.6.1) is intentionally
not loaded; the scaler/encoder are applied separately and assembled into
the trained final-7 feature order.
"""

from __future__ import annotations

import io
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
STATIC_DIR = Path(__file__).resolve().parent / "static"

TRANSACTION_TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
REQUIRED_CSV_COLUMNS = [
    "step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
    "nameDest", "oldbalanceDest", "newbalanceDest",
]
# snake_case accepted as alternative CSV headers
CSV_COLUMN_ALIASES = {
    "name_orig": "nameOrig", "oldbalance_org": "oldbalanceOrg",
    "newbalance_orig": "newbalanceOrig", "name_dest": "nameDest",
    "oldbalance_dest": "oldbalanceDest", "newbalance_dest": "newbalanceDest",
}


class TransactionInput(BaseModel):
    step: int = Field(ge=1, le=10000)
    type: Literal["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
    amount: float = Field(ge=0)
    nameOrig: str = Field(min_length=1, max_length=50)
    oldbalanceOrg: float = Field(ge=0)
    newbalanceOrig: float = Field(ge=0)
    nameDest: str = Field(min_length=1, max_length=50)
    oldbalanceDest: float = Field(ge=0)
    newbalanceDest: float = Field(ge=0)

    @field_validator("nameOrig", "nameDest", mode="before")
    @classmethod
    def _strip_name(cls, v):
        if isinstance(v, str):
            v = v.strip()
            if not v:
                raise ValueError("name must not be empty")
        return v


@lru_cache(maxsize=1)
def load_artifacts():
    required = ["final_model_xgb.joblib", "minmaxscaler.joblib",
                "onehotencoder.joblib", "artifact_info.joblib"]
    missing = [f for f in required if not (MODEL_DIR / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing model artifacts: {', '.join(missing)}")
    return {
        "model": joblib.load(MODEL_DIR / "final_model_xgb.joblib"),
        "scaler": joblib.load(MODEL_DIR / "minmaxscaler.joblib"),
        "encoder": joblib.load(MODEL_DIR / "onehotencoder.joblib"),
        "info": joblib.load(MODEL_DIR / "artifact_info.joblib"),
    }


@lru_cache(maxsize=1)
def get_shap_explainer():
    import shap

    artifacts = load_artifacts()
    return shap.TreeExplainer(artifacts["model"])


def build_final_features(raw: pd.DataFrame):
    """Raw transaction columns (camelCase) -> final-7 feature matrix."""
    artifacts = load_artifacts()
    info = artifacts["info"]
    num_columns = list(info["num_columns"])

    numeric = pd.DataFrame(index=raw.index)
    numeric["amount"] = raw["amount"].astype(float)
    numeric["oldbalance_org"] = raw["oldbalanceOrg"].astype(float)
    numeric["newbalance_orig"] = raw["newbalanceOrig"].astype(float)
    numeric["oldbalance_dest"] = raw["oldbalanceDest"].astype(float)
    numeric["newbalance_dest"] = raw["newbalanceDest"].astype(float)
    numeric["diff_new_old_balance"] = numeric["newbalance_orig"] - numeric["oldbalance_org"]
    numeric["diff_new_old_destiny"] = numeric["newbalance_dest"] - numeric["oldbalance_dest"]

    scaled = artifacts["scaler"].transform(numeric[num_columns])
    scaled_by_name = {
        col: scaled[:, i] for i, col in enumerate(num_columns)
    }

    encoder = artifacts["encoder"]
    encoded = encoder.transform(pd.DataFrame({"type": raw["type"].astype(str)}))
    encoder_names = [
        f"cat__type_{category}"
        for category in info["encoder_categories"][0]
    ]
    encoded_by_name = {
        name: encoded[:, i] for i, name in enumerate(encoder_names)
    }

    parts = []
    for col in info["final_columns"]:
        if col == "pass__step":
            parts.append(raw["step"].astype(float).to_numpy())
        elif col.startswith("num__"):
            parts.append(np.asarray(scaled_by_name[col.removeprefix("num__")], dtype=float))
        else:
            parts.append(np.asarray(encoded_by_name[col], dtype=float))
    return np.column_stack(parts)


def risk_level(probability: float) -> str:
    if probability < 0.30:
        return "Low"
    if probability <= 0.75:
        return "Medium"
    return "High"


def top_shap_reasons(features: np.ndarray, artifacts) -> list[dict]:
    try:
        explainer = get_shap_explainer()
        values = np.asarray(explainer.shap_values(features))
        if values.ndim == 3:
            values = values[:, :, 1]
        values = values.flatten()
    except Exception:
        return []
    names = list(artifacts["info"]["final_columns"])
    order = np.argsort(np.abs(values))[::-1][:3]
    return [
        {
            "feature": names[i],
            "shap_value": float(values[i]),
            "direction": "increases risk" if values[i] > 0 else "decreases risk",
        }
        for i in order
    ]


app = FastAPI(title="Fraud Detection App")


@app.get("/health")
def health():
    try:
        artifacts = load_artifacts()
        return {
            "status": "ok",
            "model_loaded": True,
            "threshold": float(artifacts["info"]["threshold"]),
        }
    except Exception as exc:
        return {"status": "degraded", "model_loaded": False, "error": str(exc)}


@app.post("/predict")
def predict(transaction: TransactionInput):
    try:
        artifacts = load_artifacts()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    raw = pd.DataFrame([transaction.model_dump()])
    features = build_final_features(raw)
    probability = float(artifacts["model"].predict_proba(features)[0, 1])
    threshold = float(artifacts["info"]["threshold"])
    return {
        "fraud_probability": probability,
        "risk_percent": round(probability * 100, 2),
        "risk_level": risk_level(probability),
        "is_fraud": bool(probability >= threshold),
        "threshold": threshold,
        "top_reasons": top_shap_reasons(features, artifacts),
    }


@app.post("/predict/csv")
async def predict_csv(file: UploadFile = File(...)):
    try:
        artifacts = load_artifacts()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    content = await file.read()
    try:
        raw = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not read CSV: {exc}") from exc

    raw = raw.rename(columns={c: CSV_COLUMN_ALIASES.get(c, c) for c in raw.columns})
    missing = [c for c in REQUIRED_CSV_COLUMNS if c not in raw.columns]
    if missing:
        raise HTTPException(
            status_code=422,
            detail=f"Missing required columns: {', '.join(missing)}",
        )
    if raw.empty:
        raise HTTPException(status_code=422, detail="CSV contains no rows")

    features = build_final_features(raw)
    probabilities = artifacts["model"].predict_proba(features)[:, 1]
    threshold = float(artifacts["info"]["threshold"])
    flagged_mask = probabilities >= threshold
    flagged = raw.loc[flagged_mask].copy()
    flagged_probabilities = probabilities[flagged_mask]

    flagged_rows = []
    for pos, (idx, row) in enumerate(flagged.iterrows()):
        flagged_rows.append({
            "row": int(idx),
            "step": int(row["step"]),
            "type": str(row["type"]),
            "amount": float(row["amount"]),
            "risk_percent": round(float(flagged_probabilities[pos]) * 100, 2),
        })

    return {
        "total_rows": int(len(raw)),
        "flagged_count": int(flagged_mask.sum()),
        "flagged_amount": float(flagged["amount"].sum()) if len(flagged) else 0.0,
        "threshold": threshold,
        "flagged_rows": flagged_rows,
    }


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
