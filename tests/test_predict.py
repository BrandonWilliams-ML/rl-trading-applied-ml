
import json

import numpy as np
import pandas as pd
import pytest

from rl_trading.features import FEATURE_COLUMNS
from rl_trading.predict import TradingPredictor


class FakeModel:
    def predict(self, observation, deterministic=True):
        assert observation.shape == (9,)
        assert np.isfinite(observation).all()

        return np.array([0.4], dtype=np.float32), None


@pytest.fixture
def market_data():
    dates = pd.bdate_range(
        "2025-01-01",
        periods=20,
    )

    close = np.linspace(100, 110, 20)

    return pd.DataFrame({
        "Date": dates.strftime("%Y-%m-%d"),
        "Open": close * 0.999,
        "High": close * 1.01,
        "Low": close * 0.99,
        "Close": close,
        "Volume": np.linspace(
            1_000_000,
            1_200_000,
            20,
        ),
    })


@pytest.fixture
def predictor_files(tmp_path):
    model_path = tmp_path / "model.zip"
    model_path.touch()

    scaler_path = tmp_path / "scaler.json"

    scaler = {
        "feature_columns": FEATURE_COLUMNS,
        "mean": {
            column: 0.0
            for column in FEATURE_COLUMNS
        },
        "scale": {
            column: 1.0
            for column in FEATURE_COLUMNS
        },
        "fit_on": "training_split_only",
    }

    scaler_path.write_text(
        json.dumps(scaler),
        encoding="utf-8",
    )

    return model_path, scaler_path


@pytest.fixture
def fake_predictor(monkeypatch):
    monkeypatch.setattr(
        "rl_trading.predict.PPO.load",
        lambda path: FakeModel(),
    )


def test_predict_returns_target_exposure(
    fake_predictor,
    market_data,
    predictor_files,
):
    model_path, scaler_path = predictor_files

    predictor = TradingPredictor(
        model_path,
        scaler_path,
    )

    result = predictor.predict(
        market_data,
        cash=10_000,
        shares=0,
    )

    assert result["target_exposure"] == pytest.approx(0.4)
    assert result["current_exposure"] == pytest.approx(0.0)
    assert result["portfolio_equity"] == pytest.approx(10_000)


def test_predict_rejects_insufficient_rows(
    fake_predictor,
    market_data,
    predictor_files,
):
    model_path, scaler_path = predictor_files

    predictor = TradingPredictor(
        model_path,
        scaler_path,
    )

    with pytest.raises(
        ValueError,
        match="11",
    ):
        predictor.predict(
            market_data.iloc[:10],
            cash=10_000,
            shares=0,
        )


def test_predict_rejects_negative_cash(
    fake_predictor,
    market_data,
    predictor_files,
):
    model_path, scaler_path = predictor_files

    predictor = TradingPredictor(
        model_path,
        scaler_path,
    )

    with pytest.raises(
        ValueError,
        match="negative",
    ):
        predictor.predict(
            market_data,
            cash=-1,
            shares=0,
        )


def test_predict_rejects_negative_shares(
    fake_predictor,
    market_data,
    predictor_files,
):
    model_path, scaler_path = predictor_files

    predictor = TradingPredictor(
        model_path,
        scaler_path,
    )

    with pytest.raises(
        ValueError,
        match="negative",
    ):
        predictor.predict(
            market_data,
            cash=10_000,
            shares=-1,
        )

