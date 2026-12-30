import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

log = logging.getLogger("telco_churn_api")
MODEL_PATH = Path(__file__).with_name("telco-churn.joblib")
Contract = Literal["Month-to-month", "One year", "Two year"]


class Features(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    tenure: int = Field(ge=0)
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float | None = Field(default=None, ge=0)
    Contract: Contract


class Batch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    items: list[Features] = Field(min_length=1, max_length=100)


class Prediction(BaseModel):
    prediction: Literal["No", "Yes"]
    churn_probability: float = Field(ge=0, le=1)


class BatchPrediction(BaseModel):
    predictions: list[Prediction]


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Model file not found: {MODEL_PATH}. Run `python train.py` first."
        )
    app.state.model = joblib.load(MODEL_PATH)
    yield


app = FastAPI(
    title="Telco Customer Churn Prediction API",
    version="1.0.0",
    description="Predicts customer churn from tenure, charges, and contract type.",
    lifespan=lifespan,
)

# Streamlit's Python server calls this API server-to-server, so CORS is not
# normally involved. These settings also allow browser-based clients if needed.
origins = os.getenv("CORS_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in origins if origin.strip()],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
)


def infer(items: list[Features]) -> list[Prediction]:
    try:
        frame = pd.DataFrame([item.model_dump() for item in items])
        frame["TotalCharges"] = pd.to_numeric(frame["TotalCharges"], errors="coerce")
        model = app.state.model
        yes_column = list(model.classes_).index(1)
        probabilities = model.predict_proba(frame)[:, yes_column]
        return [
            Prediction(
                prediction="Yes" if score >= 0.5 else "No",
                churn_probability=float(score),
            )
            for score in probabilities
        ]
    except Exception as exc:
        log.exception("Churn inference failed")
        raise HTTPException(status_code=500, detail="Prediction unavailable") from exc


@app.get("/")
def root():
    return {
        "message": "Telco Customer Churn Prediction API",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": hasattr(app.state, "model")}


@app.post("/predict", response_model=Prediction)
def predict(features: Features):
    return infer([features])[0]


@app.post("/batch_predict", response_model=BatchPrediction)
def batch_predict(batch: Batch):
    return BatchPrediction(predictions=infer(batch.items))
