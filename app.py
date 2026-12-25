"""HTTP API that returns the predicted click probability for one ad impression."""
import time
from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from train import FEATURES

MODEL_PATH = "ctr_model.pkl"


class Impression(BaseModel):
    ad_id: str = Field(..., description="Returned unchanged; not used by the model")
    banner_pos: str
    site_id: str
    site_category: str
    app_id: str
    app_category: str
    device_type: str
    device_conn_type: str
    hour_of_day: int = Field(..., ge=0, le=23)


class Prediction(BaseModel):
    ad_id: str
    click_probability: float
    server_latency_ms: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once, when the server starts."""
    if getattr(app.state, "model", None) is None:
        try:
            app.state.model = joblib.load(MODEL_PATH)
        except FileNotFoundError:
            raise RuntimeError(f"{MODEL_PATH} not found. Run prepare_data.py and train.py first.")
    yield


app = FastAPI(title="velocity-ctr-service", lifespan=lifespan)


@app.post("/predict_ctr", response_model=Prediction)
def predict_ctr(impression: Impression):
    start = time.perf_counter()
    row = pd.DataFrame([impression.model_dump(include=set(FEATURES))])
    probability = float(app.state.model.predict_proba(row[FEATURES])[0, 1])
    return Prediction(
        ad_id=impression.ad_id,
        click_probability=round(probability, 4),
        server_latency_ms=round((time.perf_counter() - start) * 1000, 3),
    )
