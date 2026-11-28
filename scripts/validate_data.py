import json
from argparse import ArgumentParser
from pathlib import Path

from rl_trading.data import validate_csv


def main():
    parser = ArgumentParser(description="Validate a previously downloaded OHLCV CSV.")
    parser.add_argument("--input", type=Path, default=Path("data/raw/AAPL.csv"))
    parser.add_argument("--start", default="2010-01-01")
    parser.add_argument("--end", default="2026-01-01")
    args = parser.parse_args()
    report = validate_csv(args.input, start=args.start, end=args.end)
    print("VALIDATION PASSED")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
