from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Dict, Any
from ml.data import FEATURES
from ml.inference import predict, explain, what_if
from ml.train import ensure_model

app = FastAPI(title="DiaLens API", version="1.0.0",
              description="Educational diabetes model prototype. Not a diagnostic service.")

class PredictionInput(BaseModel):
    Pregnancies: float = Field(ge=0, le=20)
    Glucose: float = Field(ge=0, le=400)
    BloodPressure: float = Field(ge=0, le=250)
    SkinThickness: float = Field(ge=0, le=150)
    Insulin: float = Field(ge=0, le=1500)
    BMI: float = Field(ge=0, le=100)
    DiabetesPedigreeFunction: float = Field(ge=0, le=10)
    Age: float = Field(ge=1, le=120)

class WhatIfInput(BaseModel):
    values: PredictionInput
    feature: str
    new_value: float = Field(ge=0)

@app.get("/health")
def health():
    return {"status": "ok", "service": "DiaLens API"}

@app.get("/model-info")
def model_info():
    try:
        m = ensure_model()
        return {"project":"DiaLens", "model":m["selected_model"], "demo_mode":m["demo_mode"],
                "trained_at_utc":m["trained_at_utc"], "features":FEATURES,
                "disclaimer":"Educational prototype only; not a diagnosis."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict")
def prediction(payload: PredictionInput):
    try:
        return predict(payload.model_dump())
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/explain")
def explanation(payload: PredictionInput):
    try:
        values = payload.model_dump()
        return {"contributions": explain(values), "disclaimer":"Feature contributions explain model behavior, not causality."}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/what-if")
def scenario(payload: WhatIfInput):
    try:
        return what_if(payload.values.model_dump(), payload.feature, payload.new_value)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
