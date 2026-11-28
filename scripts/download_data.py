import json
from argparse import ArgumentParser
from pathlib import Path

from rl_trading.data import download_prices


def main():
    parser = ArgumentParser(description="Download and validate adjusted daily AAPL data from Yahoo.")
    parser.add_argument("--ticker", default="AAPL")
    parser.add_argument("--start", default="2010-01-01")
    # yfinance end is exclusive; 2026-01-01 includes all of calendar year 2025.
    parser.add_argument("--end", default="2026-01-01")
    parser.add_argument("--output", type=Path, default=Path("data/raw/AAPL.csv"))
    args = parser.parse_args()
    frame, metadata = download_prices(args.ticker, args.start, args.end, args.output)
    print(f"Downloaded and validated {len(frame):,} daily rows.")
    print(f"CSV: {args.output}")
    print(f"Metadata: {args.output.with_suffix('.metadata.json')}")
    print(json.dumps({k: metadata[k] for k in
        ("ticker", "first_date", "last_date", "row_count", "csv_sha256")}, indent=2))


if __name__ == "__main__":
    main()
