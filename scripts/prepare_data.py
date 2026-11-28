from argparse import ArgumentParser
from pathlib import Path

from rl_trading.data import prepare_dataset


def main():
    parser = ArgumentParser(description="Engineer features and create chronological splits")
    parser.add_argument("--input", type=Path, default=Path("data/raw/AAPL.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--train-fraction", type=float, default=0.8)
    args = parser.parse_args()
    train, test, _ = prepare_dataset(args.input, args.output_dir, args.train_fraction)
    print(f"Train rows: {len(train):,}; test rows: {len(test):,}")
    print(f"Train end: {train.Date.iloc[-1]}; test start: {test.Date.iloc[0]}")


if __name__ == "__main__":
    main()
