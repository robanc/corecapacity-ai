"""CoreCapacity AI FastAPI prediction service."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from api.schemas import (
    ForecastRequest,
    ForecastResponse
)

from src.inference import ForecastEngine
from src.historical_comparison import compare_history

from predict import predict


@asynccontextmanager
async def lifespan(app: FastAPI):

    app.state.engine = ForecastEngine()

    yield

    app.state.engine = None


app = FastAPI(
    title="CoreCapacity AI",
    description=(
        "Machine learning-based network traffic "
        "forecasting and capacity planning using "
        "historical CESNET network measurements."
    ),
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/")
def home():

    return {
        "application": "CoreCapacity AI",
        "version": "1.0.0",
        "description": (
            "24-hour network traffic forecasting "
            "and capacity planning"
        ),
        "documentation": "/docs",
        "data_source": "CESNET-TimeSeries26",
        "mode": "historical_demonstration"
    }


@app.get("/health")
def health(request: Request):

    engine = request.app.state.engine

    if engine is None:
        raise HTTPException(
            status_code=503,
            detail="Model not ready"
        )

    return {
        "status": "healthy",
        "model_loaded": True,
        "model": engine.model_name,
        "institutions": len(engine.institutions()),
        "forecast_horizon_hours": 24
    }


@app.get("/institutions")
def institutions(request: Request):

    engine = request.app.state.engine

    return {
        "count": len(engine.institutions()),
        "institutions": [
            engine.available_range(institution)
            for institution in engine.institutions()
        ]
    }


@app.get("/model")
def model_metadata(request: Request):

    engine = request.app.state.engine

    return {
        "model_name": engine.model_name,
        "feature_count": len(engine.features),
        "feature_columns": engine.features,
        "target_transform": (
            engine.artifact["target_transform"]
        ),
        "prediction_unit": "Mbps",
        "forecast_horizon_hours": 24,
        "validation_metrics": (
            engine.artifact["validation_metrics"]
        ),
        "tuned_parameters": (
            engine.artifact["tuned_parameters"]
        ),
        "calibration_method": (
            engine.calibration["method"]
        ),
        "supported_quantiles": [
            "p80", "p90", "p95"
        ],
        "default_quantile": "p90"
    }


@app.post(
    "/forecast",
    response_model=ForecastResponse
)
def forecast(
    payload: ForecastRequest,
    request: Request
):

    engine = request.app.state.engine

    try:

        return predict(
            engine=engine,
            institution=payload.id_institution,
            forecast_origin=payload.forecast_origin,
            capacity_mbps=payload.capacity_mbps,
            quantile=payload.planning_quantile
        )

    except ValueError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from exc


@app.post("/historical-comparison")
def historical_comparison(
    payload: ForecastRequest,
    request: Request
):
    engine = request.app.state.engine

    try:
        return compare_history(
            engine=engine,
            institution=payload.id_institution,
            forecast_origin=payload.forecast_origin,
            capacity_mbps=payload.capacity_mbps,
            quantile=payload.planning_quantile
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from exc
