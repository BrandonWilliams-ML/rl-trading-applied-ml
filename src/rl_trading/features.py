"""Causal feature engineering shared by training, evaluation, and serving."""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "return_1d",
    "return_5d",
    "intraday_range",
    "close_open_return",
    "log_volume",
    "volume_change_5d",
    "volatility_10d",
]
REQUIRED_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def make_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Create features using current and past observations only (no future data)."""
    missing = set(REQUIRED_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required OHLCV columns: {sorted(missing)}")
    df = frame.copy()
    for col in REQUIRED_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if (df[["Open", "High", "Low", "Close"]] <= 0).any().any():
        raise ValueError("OHLC prices must be positive")
    if (df["Volume"] < 0).any():
        raise ValueError("Volume cannot be negative")

    close = df["Close"]
    returns = close.pct_change()
    features = pd.DataFrame(index=df.index)
    features["return_1d"] = returns
    features["return_5d"] = close.pct_change(5)
    features["intraday_range"] = (df["High"] - df["Low"]) / close
    features["close_open_return"] = (close - df["Open"]) / df["Open"]
    features["log_volume"] = np.log1p(df["Volume"])
    features["volume_change_5d"] = df["Volume"].pct_change(5).replace([np.inf, -np.inf], np.nan)
    features["volatility_10d"] = returns.rolling(10, min_periods=10).std()
    return features.replace([np.inf, -np.inf], np.nan)
