
"""Load a trained PPO policy and generate target portfolio exposure."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from .data import validate_prices
from .features import FEATURE_COLUMNS, make_features


class TradingPredictor:
    def __init__(
        self,
        model_path: str | Path,
        scaler_path: str | Path,
    ):
        model_path = Path(model_path)
        scaler_path = Path(scaler_path)

        if not model_path.is_file():
            raise FileNotFoundError(f"Model not found: {model_path}")

        if not scaler_path.is_file():
            raise FileNotFoundError(f"Scaler not found: {scaler_path}")

        self.model = PPO.load(str(model_path))

        scaler = json.loads(
            scaler_path.read_text(encoding="utf-8")
        )

        if scaler.get("feature_columns") != FEATURE_COLUMNS:
            raise ValueError(
                "Scaler feature columns do not match the feature pipeline."
            )

        self.means = pd.Series(scaler["mean"], dtype=float)
        self.scales = pd.Series(scaler["scale"], dtype=float)

        if set(self.means.index) != set(FEATURE_COLUMNS):
            raise ValueError("Scaler means are incomplete.")

        if set(self.scales.index) != set(FEATURE_COLUMNS):
            raise ValueError("Scaler scales are incomplete.")

        self.means = self.means.reindex(FEATURE_COLUMNS)
        self.scales = self.scales.reindex(FEATURE_COLUMNS)

        if not np.isfinite(self.means.to_numpy()).all():
            raise ValueError("Scaler contains invalid means.")

        if not np.isfinite(self.scales.to_numpy()).all():
            raise ValueError("Scaler contains invalid scales.")

        if (self.scales <= 0).any():
            raise ValueError("Scaler scales must be positive.")

    def predict(
        self,
        market_data: pd.DataFrame,
        cash: float,
        shares: float,
    ) -> dict:
        """Predict target exposure from the latest completed market bar."""

        if not isinstance(market_data, pd.DataFrame):
            raise TypeError("Market data must be a pandas DataFrame.")

        if not np.isfinite(cash) or not np.isfinite(shares):
            raise ValueError("Cash and shares must be finite numbers.")

        if cash < 0 or shares < 0:
            raise ValueError("Cash and shares cannot be negative.")

        if len(market_data) < 11:
            raise ValueError(
                "At least 11 chronological OHLCV rows are required."
            )

        validate_prices(market_data)

        features = make_features(market_data)
        latest_features = features.iloc[-1][FEATURE_COLUMNS]

        if latest_features.isna().any():
            raise ValueError(
                "The latest market row does not have complete features."
            )

        latest_price = float(market_data["Close"].iloc[-1])
        equity = float(cash + shares * latest_price)

        if not np.isfinite(equity) or equity <= 0:
            raise ValueError(
                "Portfolio equity must be positive and finite."
            )

        current_exposure = (shares * latest_price) / equity
        cash_fraction = cash / equity

        standardized = (
            latest_features - self.means
        ) / self.scales

        observation = np.concatenate(
            [
                standardized.to_numpy(dtype=np.float32),
                np.array(
                    [current_exposure, cash_fraction],
                    dtype=np.float32,
                ),
            ]
        ).astype(np.float32)

        if observation.shape != (9,):
            raise ValueError("Model observation must contain 9 values.")

        if not np.isfinite(observation).all():
            raise ValueError("Model observation contains invalid values.")

        action, _ = self.model.predict(
            observation,
            deterministic=True,
        )

        target_exposure = float(
            np.asarray(action).reshape(-1)[0]
        )

        target_exposure = float(
            np.clip(target_exposure, 0.0, 1.0)
        )

        return {
            "date": str(market_data["Date"].iloc[-1])[:10],
            "latest_close": latest_price,
            "portfolio_equity": equity,
            "current_exposure": float(current_exposure),
            "target_exposure": target_exposure,
        }

