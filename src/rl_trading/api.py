
"""FastAPI application for PPO trading predictions."""
from __future__ import annotations

import os
from functools import lru_cache

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .predict import TradingPredictor

MODEL_PATH = os.getenv(
    "MODEL_PATH",
    "artifacts/ppo_experiment_4/seed_7/ppo_trading.zip",
)

SCALER_PATH = os.getenv(
    "SCALER_PATH",
    "data/processed/scaler.json",
)


app = FastAPI(
    title="RL Trading Prediction API",
    description="Research API for PPO target-exposure predictions.",
    version="1.0.0",
)


class MarketBar(BaseModel):
    Date: str
    Open: float = Field(gt=0)
    High: float = Field(gt=0)
    Low: float = Field(gt=0)
    Close: float = Field(gt=0)
    Volume: float = Field(ge=0)


class PredictionRequest(BaseModel):
    market_data: list[MarketBar]
    cash: float = Field(ge=0)
    shares: float = Field(ge=0)


@lru_cache(maxsize=1)
def get_predictor() -> TradingPredictor:
    return TradingPredictor(
        model_path=MODEL_PATH,
        scaler_path=SCALER_PATH,
    )


@app.get("/")
def root():
    return {
        "service": "RL Trading Prediction API",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    try:
        get_predictor()

        return {
            "status": "healthy",
            "model_loaded": True,
        }

    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Model unavailable: {exc}",
        ) from exc


@app.post("/predict")
def predict(request: PredictionRequest):
    market_data = pd.DataFrame(
        [bar.dict() for bar in request.market_data]
    )

    try:
        predictor = get_predictor()

        return predictor.predict(
            market_data=market_data,
            cash=request.cash,
            shares=request.shares,
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Prediction failed: {exc}",
        ) from exc

