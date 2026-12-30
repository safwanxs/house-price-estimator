"""FastAPI service for House Price Estimator."""

from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.data import ENGINEERED_FEATURES, add_engineered_features
from src.train import train_and_evaluate

MODEL_PATH = Path("artifacts/house_model.joblib")
app = FastAPI(title="House Price Estimator", version="1.0.0")


class HouseFeatures(BaseModel):
    MedInc: float = Field(..., gt=0)
    HouseAge: float = Field(..., ge=1)
    AveRooms: float = Field(..., gt=0)
    AveBedrms: float = Field(..., gt=0)
    Population: float = Field(..., gt=0)
    AveOccup: float = Field(..., gt=0)
    Latitude: float
    Longitude: float


def _load_model():
    if not MODEL_PATH.exists():
        train_and_evaluate(artifacts_dir=MODEL_PATH.parent)
    return joblib.load(MODEL_PATH)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict")
def predict_price(payload: HouseFeatures) -> dict:
    df = add_engineered_features(pd.DataFrame([payload.model_dump()]))
    model = _load_model()
    pred = float(model.predict(df[ENGINEERED_FEATURES])[0])
    return {
        "predicted_median_value_100k": round(pred, 4),
        "estimated_price_usd": round(pred * 100_000, 2),
    }
