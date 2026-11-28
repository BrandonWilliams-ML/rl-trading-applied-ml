"""Expanding-window walk-forward validation for PPO trading agents."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

from rl_trading.data import validate_prices
from rl_trading.env import TradingEnv
from rl_trading.features import FEATURE_COLUMNS, make_features
from rl_trading.metrics import calculate_metrics

# Experiment configuration
DEFAULT_FOLDS = [2022, 2023, 2024, 2025]
DEFAULT_SEEDS = [7, 21, 42, 84, 123]
DEFAULT_TIMESTEPS = 100_000

INITIAL_CASH = 10_000.0
TRANSACTION_COST = 0.001

LEARNING_RATE = 3e-4
N_STEPS = 1024
BATCH_SIZE = 64
GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP_RANGE = 0.2
ENT_COEF = 0.0

RAW_DATA_PATH = Path("data/raw/AAPL.csv")
OUTPUT_ROOT = Path("artifacts/walk_forward")
RESULTS_ROOT = Path("results/walk_forward")
TENSORBOARD_ROOT = "results/tensorboard/walk_forward/"


def set_random_seeds(seed: int):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_feature_data():
    """Load raw prices and generate causal, unscaled features."""
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Raw data file not found: {RAW_DATA_PATH}"
        )

    raw = pd.read_csv(RAW_DATA_PATH)
    validate_prices(raw)

    raw["Date"] = pd.to_datetime(raw["Date"])

    # Features use current and historical observations only.
    features = make_features(raw)

    prepared = pd.concat(
        [
            raw.reset_index(drop=True),
            features.reset_index(drop=True),
        ],
        axis=1,
    )

    prepared = prepared.dropna(subset=FEATURE_COLUMNS).copy()
    prepared = prepared.sort_values("Date").reset_index(drop=True)

    if not np.isfinite(
        prepared[FEATURE_COLUMNS].to_numpy(dtype=float)
    ).all():
        raise ValueError("Features contain non-finite values.")

    if (prepared["Close"] <= 0).any():
        raise ValueError("Close prices must be positive.")

    return prepared


def create_fold_data(prepared: pd.DataFrame, test_year: int):
    """Create one chronological fold and fit a train-only scaler."""
    test_start = pd.Timestamp(f"{test_year}-01-01")
    test_end = pd.Timestamp(f"{test_year + 1}-01-01")

    train = prepared.loc[
        prepared["Date"] < test_start
    ].copy()

    test = prepared.loc[
        (prepared["Date"] >= test_start)
        & (prepared["Date"] < test_end)
    ].copy()

    if len(train) < 100 or len(test) < 2:
        raise ValueError(
            f"Insufficient data for fold {test_year}: "
            f"train={len(train)}, test={len(test)}"
        )

    # Fit scaling parameters on this fold's training data only.
    means = train[FEATURE_COLUMNS].mean()
    scales = train[FEATURE_COLUMNS].std(ddof=0)
    scales = scales.replace(0, 1.0)

    train.loc[:, FEATURE_COLUMNS] = (
        train[FEATURE_COLUMNS] - means
    ) / scales

    test.loc[:, FEATURE_COLUMNS] = (
        test[FEATURE_COLUMNS] - means
    ) / scales

    scaler = {
        "feature_columns": FEATURE_COLUMNS,
        "mean": means.to_dict(),
        "scale": scales.to_dict(),
        "fit_on": "this_fold_training_data_only",
        "train_start": train["Date"].iloc[0].strftime("%Y-%m-%d"),
        "train_end": train["Date"].iloc[-1].strftime("%Y-%m-%d"),
        "test_start": test["Date"].iloc[0].strftime("%Y-%m-%d"),
        "test_end": test["Date"].iloc[-1].strftime("%Y-%m-%d"),
    }

    return train, test, scaler


def make_buy_and_hold_curve(prices):
    """Buy at the first executable test date and hold."""
    prices = np.asarray(prices, dtype=float)
    curve = np.full(len(prices), INITIAL_CASH, dtype=float)

    entry_index = 1
    entry_price = prices[entry_index]

    shares = INITIAL_CASH / (
        entry_price * (1.0 + TRANSACTION_COST)
    )

    curve[entry_index:] = shares * prices[entry_index:]

    return curve


def evaluate_model(model, features, prices, dates, seed):
    """Evaluate one trained policy on its chronological test fold."""
    env = TradingEnv(
        features=features,
        prices=prices,
        initial_cash=INITIAL_CASH,
        transaction_cost=TRANSACTION_COST,
    )

    obs, _ = env.reset(seed=seed)

    equity_curve = [INITIAL_CASH]
    history = [{
        "date": str(dates[0]),
        "equity": INITIAL_CASH,
        "cash": INITIAL_CASH,
        "shares": 0.0,
        "exposure": 0.0,
        "drawdown": 0.0,
        "reward": 0.0,
    }]

    trades = []
    peak_equity = INITIAL_CASH
    first_entry_index = None

    for step_index in range(len(prices) - 1):
        action, _ = model.predict(obs, deterministic=True)
        action = int(np.asarray(action).item())

        previous_shares = float(env.shares)

        obs, reward, terminated, truncated, _info = env.step(action)

        price_index = step_index + 1
        current_price = float(prices[price_index])
        current_date = str(dates[price_index])

        cash = float(env.cash)
        shares = float(env.shares)
        equity = cash + shares * current_price

        exposure = (
            shares * current_price / equity
            if equity > 0
            else 0.0
        )

        peak_equity = max(peak_equity, equity)
        drawdown = (
            (peak_equity - equity) / peak_equity
            if peak_equity > 0
            else 0.0
        )

        equity_curve.append(equity)

        history.append({
            "date": current_date,
            "equity": equity,
            "cash": cash,
            "shares": shares,
            "exposure": exposure,
            "drawdown": drawdown,
            "reward": float(reward),
        })

        trade_action = None

        if shares > previous_shares + 1e-8:
            trade_action = "buy"

            if first_entry_index is None:
                first_entry_index = price_index

        elif shares < previous_shares - 1e-8:
            trade_action = "sell"

        if trade_action is not None:
            trades.append({
                "date": current_date,
                "action": trade_action,
                "price": current_price,
                "shares_before": previous_shares,
                "shares_after": shares,
                "equity": equity,
                "price_index": price_index,
            })

        if terminated or truncated:
            break

    equity_curve = np.asarray(equity_curve, dtype=float)

    agent_metrics = calculate_metrics(
        equity_curve,
        trades=len(trades),
    )

    buy_hold_metrics = calculate_metrics(
        make_buy_and_hold_curve(prices),
        trades=1,
    )

    same_entry_metrics = None

    if first_entry_index is not None:

        # Benchmark starts with the same initial capital on the
        # agent's first entry date.
        same_entry_curve = np.full(
            len(prices),
            INITIAL_CASH,
            dtype=float,
        )

        entry_price = prices[first_entry_index]
        benchmark_shares = INITIAL_CASH / (
            entry_price * (1.0 + TRANSACTION_COST)
        )

        same_entry_curve[first_entry_index:] = (
            benchmark_shares * prices[first_entry_index:]
        )

        same_entry_metrics = calculate_metrics(
            same_entry_curve,
            trades=1,
        )

    summary = {
        "agent": agent_metrics,
        "buy_and_hold": buy_hold_metrics,
        "same_entry_buy_and_hold": same_entry_metrics,
        "excess_return_vs_buy_and_hold": (
            agent_metrics["total_return"]
            - buy_hold_metrics["total_return"]
        ),
        "excess_return_vs_same_entry": (
            agent_metrics["total_return"]
            - same_entry_metrics["total_return"]
            if same_entry_metrics is not None
            else None
        ),
        "first_entry_date": (
            str(dates[first_entry_index])
            if first_entry_index is not None
            else None
        ),
        "history": history,
        "trades": trades,
    }

    return summary


def train_and_evaluate_one(
    train_df,
    test_df,
    test_year,
    seed,
    total_timesteps,
    scaler,
):
    """Train one fold/seed model and evaluate it on the next year."""
    print("\n" + "=" * 70)
    print(f"FOLD {test_year} | SEED {seed}")
    print("=" * 70)

    train_features = train_df[FEATURE_COLUMNS].to_numpy(
        dtype="float32"
    )
    train_prices = train_df["Close"].to_numpy(dtype="float64")

    test_features = test_df[FEATURE_COLUMNS].to_numpy(
        dtype="float32"
    )
    test_prices = test_df["Close"].to_numpy(dtype="float64")

    test_dates = (
        test_df["Date"]
        .dt.strftime("%Y-%m-%d")
        .to_numpy()
    )

    set_random_seeds(seed)

    env = TradingEnv(
        features=train_features,
        prices=train_prices,
        initial_cash=INITIAL_CASH,
        transaction_cost=TRANSACTION_COST,
    )

    check_env(env, warn=True)

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=LEARNING_RATE,
        n_steps=N_STEPS,
        batch_size=BATCH_SIZE,
        gamma=GAMMA,
        gae_lambda=GAE_LAMBDA,
        clip_range=CLIP_RANGE,
        ent_coef=ENT_COEF,
        verbose=1,
        seed=seed,
        tensorboard_log=TENSORBOARD_ROOT,
        device="cpu",
    )

    model.learn(
        total_timesteps=total_timesteps,
        progress_bar=False,
        tb_log_name=f"fold_{test_year}_seed_{seed}",
    )

    fold_dir = OUTPUT_ROOT / f"fold_{test_year}"
    seed_dir = fold_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    model.save(str(seed_dir / "ppo_trading"))

    metadata = {
        "algorithm": "PPO",
        "policy": "MlpPolicy",
        "fold_year": test_year,
        "seed": seed,
        "total_timesteps": total_timesteps,
        "training_start": str(train_df["Date"].iloc[0].date()),
        "training_end": str(train_df["Date"].iloc[-1].date()),
        "testing_start": str(test_df["Date"].iloc[0].date()),
        "testing_end": str(test_df["Date"].iloc[-1].date()),
        "training_observations": len(train_df),
        "testing_observations": len(test_df),
        "learning_rate": LEARNING_RATE,
        "n_steps": N_STEPS,
        "batch_size": BATCH_SIZE,
        "gamma": GAMMA,
        "gae_lambda": GAE_LAMBDA,
        "clip_range": CLIP_RANGE,
        "ent_coef": ENT_COEF,
        "transaction_cost": TRANSACTION_COST,
        "initial_cash": INITIAL_CASH,
        "feature_columns": FEATURE_COLUMNS,
        "observation_size": len(FEATURE_COLUMNS) + 2,
        "action_mapping": {
            "0": "hold",
            "1": "toggle_cash_or_long",
        },
    }

    (seed_dir / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    # Save the fold scaler alongside the fold's models.
    scaler_path = fold_dir / "scaler.json"
    scaler_path.write_text(
        json.dumps(scaler, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"\nEvaluating fold {test_year}, seed {seed}...")

    evaluation = evaluate_model(
        model=model,
        features=test_features,
        prices=test_prices,
        dates=test_dates,
        seed=seed,
    )

    summary = {
        "fold_year": test_year,
        "seed": seed,
        "test_start": str(test_dates[0]),
        "test_end": str(test_dates[-1]),
        "training_observations": len(train_df),
        "testing_observations": len(test_df),
        "ppo_entry_date": evaluation["first_entry_date"],
        "agent": evaluation["agent"],
        "buy_and_hold": evaluation["buy_and_hold"],
        "same_entry_buy_and_hold": evaluation[
            "same_entry_buy_and_hold"
        ],
        "excess_return_vs_buy_and_hold": evaluation[
            "excess_return_vs_buy_and_hold"
        ],
        "excess_return_vs_same_entry": evaluation[
            "excess_return_vs_same_entry"
        ],
    }

    result_dir = RESULTS_ROOT / f"fold_{test_year}" / f"seed_{seed}"
    result_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(evaluation["history"]).to_csv(
        result_dir / "position_history.csv",
        index=False,
    )

    pd.DataFrame(evaluation["trades"]).to_csv(
        result_dir / "trades.csv",
        index=False,
    )

    (result_dir / "evaluation.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print(
        f"Fold {test_year}, seed {seed}: "
        f"return={summary['agent']['total_return']:.2%}, "
        f"Sharpe={summary['agent']['annualized_sharpe']:.3f}, "
        f"drawdown={summary['agent']['max_drawdown']:.2%}, "
        f"trades={summary['agent']['trades']}"
    )

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Expanding-window PPO walk-forward validation."
    )

    parser.add_argument(
        "--folds",
        nargs="+",
        type=int,
        default=DEFAULT_FOLDS,
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=DEFAULT_SEEDS,
    )

    parser.add_argument(
        "--timesteps",
        type=int,
        default=DEFAULT_TIMESTEPS,
    )

    args = parser.parse_args()

    if args.timesteps <= 0:
        raise ValueError("--timesteps must be positive.")

    prepared = load_feature_data()

    print("Walk-forward PPO experiment")
    print(f"Folds: {args.folds}")
    print(f"Seeds: {args.seeds}")
    print(f"Timesteps per model: {args.timesteps}")
    print(
        f"Available data: {prepared['Date'].iloc[0].date()} "
        f"to {prepared['Date'].iloc[-1].date()}"
    )

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

    all_summaries = []

    for test_year in args.folds:
        print("\n" + "#" * 70)
        print(f"PREPARING WALK-FORWARD FOLD: {test_year}")
        print("#" * 70)

        train_df, test_df, scaler = create_fold_data(
            prepared,
            test_year,
        )

        print(
            f"Training: {train_df['Date'].iloc[0].date()} "
            f"to {train_df['Date'].iloc[-1].date()} "
            f"({len(train_df)} observations)"
        )
        print(
            f"Testing:  {test_df['Date'].iloc[0].date()} "
            f"to {test_df['Date'].iloc[-1].date()} "
            f"({len(test_df)} observations)"
        )

        fold_summaries = []

        for seed in args.seeds:
            summary = train_and_evaluate_one(
                train_df=train_df,
                test_df=test_df,
                test_year=test_year,
                seed=seed,
                total_timesteps=args.timesteps,
                scaler=scaler,
            )

            fold_summaries.append(summary)
            all_summaries.append(summary)

        fold_results_path = (
            RESULTS_ROOT
            / f"fold_{test_year}"
            / "fold_evaluation.json"
        )

        fold_results_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        fold_results_path.write_text(
            json.dumps(fold_summaries, indent=2, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )

    # Consolidated results across all folds and seeds.
    rows = []

    for result in all_summaries:
        agent = result["agent"]
        benchmark = result["buy_and_hold"]

        rows.append({
            "fold_year": result["fold_year"],
            "seed": result["seed"],
            "agent_return": agent["total_return"],
            "agent_cagr": agent["cagr"],
            "agent_sharpe": agent["annualized_sharpe"],
            "agent_max_drawdown": agent["max_drawdown"],
            "agent_trades": agent["trades"],
            "buy_hold_return": benchmark["total_return"],
            "excess_return_vs_buy_hold": (
                result["excess_return_vs_buy_and_hold"]
            ),
            "ppo_entry_date": result["ppo_entry_date"],
        })

    comparison = pd.DataFrame(rows)

    comparison.to_csv(
        RESULTS_ROOT / "walk_forward_evaluation.csv",
        index=False,
    )

    (RESULTS_ROOT / "walk_forward_evaluation.json").write_text(
        json.dumps(all_summaries, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    experiment_metadata = {
        "experiment": "expanding_window_walk_forward",
        "folds": args.folds,
        "seeds": args.seeds,
        "timesteps_per_model": args.timesteps,
        "entropy_coefficient": ENT_COEF,
        "initial_cash": INITIAL_CASH,
        "transaction_cost": TRANSACTION_COST,
        "feature_columns": FEATURE_COLUMNS,
        "training_window": "expanding",
        "test_window": "one_calendar_year",
    }

    (OUTPUT_ROOT / "experiment_metadata.json").write_text(
        json.dumps(experiment_metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n" + "=" * 75)
    print("WALK-FORWARD VALIDATION COMPLETE")
    print("=" * 75)

    print(
        comparison[
            [
                "fold_year",
                "seed",
                "agent_return",
                "agent_sharpe",
                "agent_max_drawdown",
                "agent_trades",
            ]
        ].to_string(index=False)
    )

    print("\nResults saved under:", RESULTS_ROOT)
    print("Models saved under:", OUTPUT_ROOT)


if __name__ == "__main__":
    main()
