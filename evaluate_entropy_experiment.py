"""Evaluate PPO entropy-experiment seeds on the held-out test period.

Uses the same evaluation methodology as evaluate_multi_seed.py.
Saves results separately under results/entropy_experiment/.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from rl_trading.env import TradingEnv
from rl_trading.features import FEATURE_COLUMNS
from rl_trading.metrics import calculate_metrics

SEEDS = [7, 21, 42, 84, 123]

INITIAL_CASH = 10_000.0
TRANSACTION_COST = 0.001
ENTROPY_COEFFICIENT = 0.01

DATA_PATH = Path("data/processed/test.csv")
MODEL_ROOT = Path("artifacts/entropy_experiment")
RESULTS_ROOT = Path("results/entropy_experiment")


def make_buy_and_hold_curve(
    prices,
    entry_index,
    initial_cash=INITIAL_CASH,
    transaction_cost=TRANSACTION_COST,
):
    """Create an equity curve for buying once and holding."""

    prices = np.asarray(prices, dtype=float)
    curve = np.full(len(prices), initial_cash, dtype=float)

    if entry_index is None or entry_index >= len(prices):
        return curve

    entry_price = prices[entry_index]
    shares = initial_cash / (entry_price * (1.0 + transaction_cost))

    curve[entry_index:] = shares * prices[entry_index:]

    return curve


def evaluate_one_seed(seed, features, prices, dates):
    """Load and evaluate one entropy-experiment PPO model."""

    model_path = MODEL_ROOT / f"seed_{seed}" / "ppo_trading.zip"

    if not model_path.exists():
        raise FileNotFoundError(f"Missing model: {model_path}")

    print(f"\nEvaluating entropy experiment, seed {seed}...")

    model = PPO.load(str(model_path))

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

        # The environment executes each action at the next day's close.
        price_index = step_index + 1
        current_price = float(prices[price_index])
        current_date = str(dates[price_index])

        current_cash = float(env.cash)
        current_shares = float(env.shares)
        equity = current_cash + current_shares * current_price

        exposure = (
            current_shares * current_price / equity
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
            "cash": current_cash,
            "shares": current_shares,
            "exposure": exposure,
            "drawdown": drawdown,
            "reward": float(reward),
        })

        # Count actual position changes, not every action.
        if current_shares > previous_shares + 1e-8:
            trade_action = "buy"

            if first_entry_index is None:
                first_entry_index = price_index

        elif current_shares < previous_shares - 1e-8:
            trade_action = "sell"

        else:
            trade_action = None

        if trade_action is not None:
            trades.append({
                "date": current_date,
                "action": trade_action,
                "price": current_price,
                "shares_before": previous_shares,
                "shares_after": current_shares,
                "equity": equity,
                "price_index": price_index,
            })

        if terminated or truncated:
            break

    equity_curve = np.asarray(equity_curve, dtype=float)

    # Agent metrics.
    agent_metrics = calculate_metrics(
        equity_curve,
        trades=len(trades),
    )

    # Benchmark 1: buy and hold from the first executable test date.
    buy_hold_curve = make_buy_and_hold_curve(
        prices,
        entry_index=1,
    )

    buy_hold_metrics = calculate_metrics(
        buy_hold_curve,
        trades=1,
    )

    # Benchmark 2: buy and hold from the agent's first entry date.
    same_entry_metrics = None

    if first_entry_index is not None:
        same_entry_curve = make_buy_and_hold_curve(
            prices,
            entry_index=first_entry_index,
        )

        same_entry_metrics = calculate_metrics(
            same_entry_curve,
            trades=1,
        )

    agent_return = agent_metrics["total_return"]
    buy_hold_return = buy_hold_metrics["total_return"]

    same_entry_return = (
        same_entry_metrics["total_return"]
        if same_entry_metrics is not None
        else None
    )

    summary = {
        "experiment": "entropy_bonus",
        "entropy_coefficient": ENTROPY_COEFFICIENT,
        "seed": seed,
        "test_start": str(dates[0]),
        "test_end": str(dates[-1]),
        "ppo_entry_date": (
            str(dates[first_entry_index])
            if first_entry_index is not None
            else None
        ),
        "agent": agent_metrics,
        "buy_and_hold": buy_hold_metrics,
        "same_entry_buy_and_hold": same_entry_metrics,
        "excess_return_vs_buy_and_hold": (
            agent_return - buy_hold_return
        ),
        "excess_return_vs_same_entry": (
            agent_return - same_entry_return
            if same_entry_return is not None
            else None
        ),
    }

    # Save detailed results for this seed.
    seed_results_dir = RESULTS_ROOT / f"seed_{seed}"
    seed_results_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(history).to_csv(
        seed_results_dir / "position_history.csv",
        index=False,
    )

    pd.DataFrame(trades).to_csv(
        seed_results_dir / "trades.csv",
        index=False,
    )

    (seed_results_dir / "evaluation.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print(
        f"  Agent return: {agent_return:.2%} | "
        f"Buy-and-hold: {buy_hold_return:.2%} | "
        f"Trades: {len(trades)}"
    )

    return summary


def main():
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

    test_df = pd.read_csv(DATA_PATH)

    features = test_df[FEATURE_COLUMNS].to_numpy(dtype="float32")
    prices = test_df["Close"].to_numpy(dtype="float64")
    dates = (
        pd.to_datetime(test_df["Date"])
        .dt.strftime("%Y-%m-%d")
        .to_numpy()
    )

    if len(test_df) < 2:
        raise ValueError("Test dataset must contain at least two rows.")

    if not np.isfinite(features).all():
        raise ValueError("Test features contain non-finite values.")

    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Test prices must be finite and positive.")

    summaries = []

    for seed in SEEDS:
        summary = evaluate_one_seed(
            seed=seed,
            features=features,
            prices=prices,
            dates=dates,
        )

        summaries.append(summary)

    # Save complete results.
    (RESULTS_ROOT / "entropy_experiment_evaluation.json").write_text(
        json.dumps(summaries, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    # Create a compact comparison table.
    rows = []

    for result in summaries:
        agent = result["agent"]
        buy_hold = result["buy_and_hold"]
        same_entry = result["same_entry_buy_and_hold"]

        rows.append({
            "seed": result["seed"],
            "agent_return": agent["total_return"],
            "agent_cagr": agent["cagr"],
            "agent_sharpe": agent["annualized_sharpe"],
            "agent_max_drawdown": agent["max_drawdown"],
            "agent_trades": agent["trades"],
            "buy_hold_return": buy_hold["total_return"],
            "same_entry_return": (
                same_entry["total_return"]
                if same_entry is not None
                else None
            ),
            "excess_return_vs_buy_hold": (
                result["excess_return_vs_buy_and_hold"]
            ),
            "excess_return_vs_same_entry": (
                result["excess_return_vs_same_entry"]
            ),
            "ppo_entry_date": result["ppo_entry_date"],
        })

    comparison = pd.DataFrame(rows)

    comparison.to_csv(
        RESULTS_ROOT / "entropy_experiment_evaluation.csv",
        index=False,
    )

    print("\n" + "=" * 70)
    print("ENTROPY EXPERIMENT EVALUATION COMPLETE")
    print(f"Entropy coefficient: {ENTROPY_COEFFICIENT}")
    print("=" * 70)

    print(
        comparison[
            [
                "seed",
                "agent_return",
                "agent_sharpe",
                "agent_max_drawdown",
                "agent_trades",
                "excess_return_vs_same_entry",
            ]
        ].to_string(index=False)
    )

    print("\nResults saved under:", RESULTS_ROOT)


if __name__ == "__main__":
    main()
