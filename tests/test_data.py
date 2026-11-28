import pandas as pd
import pytest

from rl_trading.data import validate_prices


def sample_prices():
    return pd.DataFrame({
        "Date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
        "Open": [100.0, 101.0], "High": [103.0, 104.0],
        "Low": [99.0, 100.0], "Close": [102.0, 103.0],
        "Volume": [1000, 1200],
    })


def test_valid_prices_pass():
    report = validate_prices(sample_prices(), start="2024-01-01", end="2024-01-05")
    assert report["row_count"] == 2
    assert report["ohlc_bounds_valid"] is True


def test_duplicate_dates_fail():
    frame = sample_prices()
    frame.loc[1, "Date"] = frame.loc[0, "Date"]
    with pytest.raises(ValueError, match="Duplicate"):
        validate_prices(frame)


def test_invalid_high_fails():
    frame = sample_prices()
    frame.loc[0, "High"] = 98.0
    with pytest.raises(ValueError, match="OHLC consistency"):
        validate_prices(frame)


def test_negative_volume_fails():
    frame = sample_prices()
    frame.loc[0, "Volume"] = -1
    with pytest.raises(ValueError, match="Volume"):
        validate_prices(frame)


def test_exclusive_end_date_is_enforced():
    with pytest.raises(ValueError, match="exclusive end"):
        validate_prices(sample_prices(), end="2024-01-03")
