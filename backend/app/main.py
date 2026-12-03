from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, Depends, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.database import init_db, get_db, PredictionLog
from app.weather import NIGERIA_REGIONS, fetch_live_climate

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "rf_model.pkl"
SCALER_PATH = BASE_DIR / "models" / "scaler.pkl"

FEATURE_COLS = ["precipitation", "temperature", "ndvi", "soil_moisture"]

RISK_METADATA = {
    0: {
        "label": "Low Risk",
        "advisory": "Normal soil and rainfall conditions. Maintain standard irrigation and crop monitoring.",
    },
    1: {
        "label": "Moderate Drought Risk",
        "advisory": "Early moisture deficit detected. Conserve water, apply mulching, and prioritize drought-tolerant crops.",
    },
    2: {
        "label": "Severe Drought Risk",
        "advisory": "Critical drought conditions. Activate emergency irrigation reserves and issue local agricultural alerts.",
    },
}

rf_model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        init_db()
    except Exception as exc:
        print(f"Database startup warning: {exc}")
    yield


app = FastAPI(
    title="Nigeria Drought Early-Warning API",
    description="Random Forest drought risk classification powered by live Open-Meteo climate data.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ManualClimateInput(BaseModel):
    precipitation: float = Field(..., ge=0, description="Precipitation in mm")
    temperature: float = Field(..., description="Temperature in Celsius")
    ndvi: float = Field(..., ge=-1.0, le=1.0, description="Normalized Difference Vegetation Index")
    soil_moisture: float = Field(..., ge=0.0, le=1.0, description="Volumetric soil moisture (m³/m³)")


def run_inference(precipitation: float, temperature: float, ndvi: float, soil_moisture: float) -> dict:
    df = pd.DataFrame(
        [[precipitation, temperature, ndvi, soil_moisture]],
        columns=FEATURE_COLS,
    )
    scaled_features = scaler.transform(df)
    pred_class = int(rf_model.predict(scaled_features)[0])
    probabilities = rf_model.predict_proba(scaled_features)[0]
    confidence = round(float(np.max(probabilities)) * 100, 2)

    meta = RISK_METADATA.get(pred_class, {"label": f"Class {pred_class}", "advisory": "Monitor conditions."})
    return {
        "risk_class": pred_class,
        "risk_label": meta["label"],
        "confidence_percent": confidence,
        "advisory": meta["advisory"],
    }


@app.get("/")
def read_root():
    return {
        "service": "Nigeria Drought Early-Warning API",
        "status": "online",
        "docs_url": "/docs",
        "health_url": "/health",
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": rf_model is not None,
        "scaler_loaded": scaler is not None,
    }


@app.get("/regions")
def list_regions():
    return NIGERIA_REGIONS


@app.post("/predict")
def predict_manual(payload: ManualClimateInput):
    result = run_inference(
        precipitation=payload.precipitation,
        temperature=payload.temperature,
        ndvi=payload.ndvi,
        soil_moisture=payload.soil_moisture,
    )
    return {"inputs": payload.model_dump(), **result}


@app.get("/predict/live")
def predict_live(
    region: Optional[str] = Query(default="kano", description="Preset region key (e.g. kano, maiduguri, lagos)"),
    lat: Optional[float] = Query(default=None, description="Custom latitude"),
    lon: Optional[float] = Query(default=None, description="Custom longitude"),
    ndvi: Optional[float] = Query(default=None, ge=-1.0, le=1.0, description="Optional satellite NDVI override"),
    db: Session = Depends(get_db),
):
    region_key = (region or "").lower()
    if lat is not None and lon is not None:
        location_name = f"Custom ({lat:.2f}, {lon:.2f})"
        target_lat, target_lon = lat, lon
        resolved_ndvi = ndvi if ndvi is not None else 0.35
    elif region_key in NIGERIA_REGIONS:
        preset = NIGERIA_REGIONS[region_key]
        location_name = preset["name"]
        target_lat, target_lon = preset["lat"], preset["lon"]
        resolved_ndvi = ndvi if ndvi is not None else preset["baseline_ndvi"]
    else:
        raise HTTPException(status_code=400, detail="Provide a valid preset 'region' or both 'lat' and 'lon'.")

    live_weather = fetch_live_climate(target_lat, target_lon)
    prediction = run_inference(
        precipitation=live_weather["precipitation"],
        temperature=live_weather["temperature"],
        ndvi=resolved_ndvi,
        soil_moisture=live_weather["soil_moisture"],
    )

    log_entry = PredictionLog(
        location=location_name,
        latitude=target_lat,
        longitude=target_lon,
        precipitation=live_weather["precipitation"],
        temperature=live_weather["temperature"],
        ndvi=resolved_ndvi,
        soil_moisture=live_weather["soil_moisture"],
        risk_class=prediction["risk_class"],
        risk_label=prediction["risk_label"],
        confidence=prediction["confidence_percent"],
    )
    db.add(log_entry)
    db.commit()
    db.refresh(log_entry)

    return {
        "id": log_entry.id,
        "location": location_name,
        "coordinates": {"lat": target_lat, "lon": target_lon},
        "climate_readings": {
            "precipitation": live_weather["precipitation"],
            "temperature": live_weather["temperature"],
            "ndvi": resolved_ndvi,
            "soil_moisture": live_weather["soil_moisture"],
        },
        **prediction,
    }


@app.get("/predictions")
def get_prediction_history(limit: int = Query(default=10, le=50), db: Session = Depends(get_db)):
    records = db.query(PredictionLog).order_by(PredictionLog.created_at.desc()).limit(limit).all()
    return [
        {
            "id": r.id,
            "location": r.location,
            "precipitation": r.precipitation,
            "temperature": r.temperature,
            "ndvi": r.ndvi,
            "soil_moisture": r.soil_moisture,
            "risk_class": r.risk_class,
            "risk_label": r.risk_label,
            "confidence": r.confidence,
            "created_at": r.created_at.isoformat(),
        }
        for r in records
    ]