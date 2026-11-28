"""Yahoo Finance acquisition and strict validation for daily OHLCV data."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yfinance as yf

from .features import FEATURE_COLUMNS, make_features

REQUIRED_PRICE_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
ACTION_COLUMNS = ["Dividends", "Stock Splits"]
RAW_COLUMNS = REQUIRED_PRICE_COLUMNS + ACTION_COLUMNS


def _flatten_yfinance_columns(frame: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Normalize yfinance's version-dependent column layout to simple field names."""
    if isinstance(frame.columns, pd.MultiIndex):
        for level in range(frame.columns.nlevels):
            values = frame.columns.get_level_values(level)
            if ticker in set(map(str, values)):
                frame = frame.xs(ticker, axis=1, level=level, drop_level=True)
                break
        if isinstance(frame.columns, pd.MultiIndex):
            frame.columns = frame.columns.get_level_values(0)
    return frame


def validate_prices(frame: pd.DataFrame, *, start: str | None = None,
                    end: str | None = None) -> dict:
    """Raise ValueError for malformed data. `end` is exclusive."""
    if frame.empty:
        raise ValueError("Dataset is empty.")
    missing = [c for c in REQUIRED_PRICE_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    data = frame.copy()
    if "Date" not in data.columns:
        if isinstance(data.index, pd.DatetimeIndex):
            data = data.rename_axis("Date").reset_index()
        else:
            raise ValueError("A Date column or DatetimeIndex is required.")
    parsed_dates = pd.to_datetime(data["Date"], errors="coerce")
    if parsed_dates.isna().any():
        raise ValueError("Date contains missing or unparseable values.")
    # Preserve naive YYYY-MM-DD exchange dates; convert aware timestamps to NY exchange dates.
    def exchange_date(value):
        stamp = pd.Timestamp(value)
        if stamp.tzinfo is not None:
            return stamp.tz_convert("America/New_York").date()
        return stamp.date()
    dates = parsed_dates.map(exchange_date)
    if dates.duplicated().any():
        raise ValueError("Duplicate trading dates detected.")
    if not dates.is_monotonic_increasing:
        raise ValueError("Dates must be sorted in ascending order.")

    for column in REQUIRED_PRICE_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    if data[REQUIRED_PRICE_COLUMNS].isna().any().any():
        raise ValueError("OHLCV columns contain missing or non-numeric values.")
    if not (data[["Open", "High", "Low", "Close"]] > 0).all().all():
        raise ValueError("OHLC prices must all be positive.")
    if (data["Volume"] < 0).any():
        raise ValueError("Volume cannot be negative.")
    eps = 1e-8
    invalid_high = data["High"] + eps < data[["Open", "Low", "Close"]].max(axis=1)
    invalid_low = data["Low"] - eps > data[["Open", "High", "Close"]].min(axis=1)
    if invalid_high.any() or invalid_low.any():
        raise ValueError("OHLC consistency check failed (High/Low bounds).")
    if start is not None and min(dates) < pd.Timestamp(start).date():
        raise ValueError(f"Found observations earlier than requested start {start}.")
    if end is not None and max(dates) >= pd.Timestamp(end).date():
        raise ValueError(f"Found observations on/after exclusive end date {end}.")
    return {
        "row_count": len(data), "first_date": str(min(dates)),
        "last_date": str(max(dates)), "missing_values_in_required_fields": 0,
        "duplicate_dates": 0, "ohlc_bounds_valid": True,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_prices(ticker: str, start: str, end: str, output: Path) -> tuple[pd.DataFrame, dict]:
    """Download adjusted daily OHLCV and corporate-action columns from Yahoo.

    start is inclusive and end is exclusive. auto_adjust=True adjusts all OHLC prices.
    """
    ticker = ticker.upper().strip()
    if not ticker:
        raise ValueError("Ticker cannot be empty.")
    if pd.Timestamp(start) >= pd.Timestamp(end):
        raise ValueError("Start date must be earlier than end date.")

    history = yf.Ticker(ticker).history(
        start=start, end=end, interval="1d", auto_adjust=True, actions=True,
        repair=False, keepna=False, timeout=30,
    )
    if history is None or history.empty:
        raise RuntimeError(
            f"Yahoo returned no rows for {ticker} ({start} to {end}). "
            "Check network access, ticker, dates, and Yahoo availability."
        )
    history = _flatten_yfinance_columns(history.copy(), ticker)
    history.index = pd.to_datetime(history.index)
    history.index.name = "Date"
    history = history.reset_index()
    for column in ACTION_COLUMNS:
        if column not in history.columns:
            history[column] = 0.0
    history = history[["Date"] + RAW_COLUMNS].copy()
    history["Date"] = pd.to_datetime(history["Date"]).dt.strftime("%Y-%m-%d")
    for column in RAW_COLUMNS:
        history[column] = pd.to_numeric(history[column], errors="coerce")

    summary = validate_prices(history, start=start, end=end)
    if summary["row_count"] < 100:
        raise ValueError(f"Only {summary['row_count']} rows returned; unexpectedly few for this date range.")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    history.to_csv(output, index=False, float_format="%.10g")
    metadata = {
        "source": "Yahoo Finance via yfinance", "ticker": ticker,
        "requested_start_inclusive": start, "requested_end_exclusive": end,
        "interval": "1d", "price_adjustment": "auto_adjust=True (OHLC adjusted)",
        "corporate_actions_included": True, "repair": False,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "yfinance_version": getattr(yf, "__version__", "unknown"),
        **summary, "csv_file": output.name, "csv_sha256": _sha256(output),
    }
    output.with_suffix(".metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return history, metadata


def validate_csv(path: Path, *, start: str | None = None, end: str | None = None) -> dict:
    """Validate an existing CSV offline; does not contact Yahoo."""
    report = validate_prices(pd.read_csv(path), start=start, end=end)
    report["file"] = str(path)
    report["sha256"] = _sha256(Path(path))
    return report
    

def prepare_dataset(
    input_path: Path,
    output_dir: Path,
    train_fraction: float = 0.8,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Create causal features, chronological splits, and train-only scaling."""

    input_path = Path(input_path)
    output_dir = Path(output_dir)

    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1.")

    if not input_path.exists():
        raise FileNotFoundError(f"Raw data file not found: {input_path}")

    # Load and validate the original market data.
    raw = pd.read_csv(input_path)
    validate_prices(raw)

    if "Date" not in raw.columns:
        raise ValueError("Input CSV must contain a Date column.")

    raw["Date"] = pd.to_datetime(raw["Date"]).dt.strftime("%Y-%m-%d")

    # Generate features using current and historical observations only.
    features = make_features(raw)

    # Preserve dates, original prices, and corporate-action columns.
    prepared = pd.concat(
        [raw.reset_index(drop=True), features.reset_index(drop=True)],
        axis=1,
    )

    # Remove rows where rolling feature calculations are incomplete.
    prepared = prepared.dropna(subset=FEATURE_COLUMNS).copy()

    if not prepared[FEATURE_COLUMNS].apply(
        lambda column: pd.to_numeric(column, errors="coerce")
    ).notna().all().all():
        raise ValueError("Feature data contains non-numeric values.")

    if len(prepared) < 20:
        raise ValueError(
            f"Only {len(prepared)} usable rows remain after feature engineering."
        )

    # Split chronologically. Never randomly shuffle financial time series.
    split_index = int(len(prepared) * train_fraction)

    if split_index < 2 or len(prepared) - split_index < 2:
        raise ValueError("Not enough rows for the requested train/test split.")

    train = prepared.iloc[:split_index].copy()
    test = prepared.iloc[split_index:].copy()

    # Fit the scaler on training observations only.
    means = train[FEATURE_COLUMNS].mean()
    stds = train[FEATURE_COLUMNS].std(ddof=0).replace(0, 1.0)

    train.loc[:, FEATURE_COLUMNS] = (
        train[FEATURE_COLUMNS] - means
    ) / stds

    # Apply the training scaler unchanged to the held-out test observations.
    test.loc[:, FEATURE_COLUMNS] = (
        test[FEATURE_COLUMNS] - means
    ) / stds

    # Save reproducible preprocessing parameters.
    output_dir.mkdir(parents=True, exist_ok=True)

    scaler = {
        "feature_columns": FEATURE_COLUMNS,
        "mean": means.to_dict(),
        "scale": stds.to_dict(),
        "fit_on": "training_split_only",
    }

    (output_dir / "scaler.json").write_text(
        json.dumps(scaler, indent=2) + "\n",
        encoding="utf-8",
    )

    train.to_csv(output_dir / "train.csv", index=False)
    test.to_csv(output_dir / "test.csv", index=False)

    print(f"Prepared {len(prepared):,} usable rows.")
    print(f"Training observations: {len(train):,}")
    print(f"Testing observations: {len(test):,}")
    print(f"Training period: {train.Date.iloc[0]} to {train.Date.iloc[-1]}")
    print(f"Testing period: {test.Date.iloc[0]} to {test.Date.iloc[-1]}")

    return train, test, scaler

