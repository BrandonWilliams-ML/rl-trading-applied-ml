
"""Evaluate PPO and compare against two buy-and-hold benchmarks."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from rl_trading.env import TradingEnv
from rl_trading.features import FEATURE_COLUMNS
from rl_trading.metrics import calculate_metrics

INITIAL_CASH = 10_000.0
TRANSACTION_COST = 0.001

ACTION_NAMES = {
    0: "hold",
    1: "toggle_position",
}


def run_policy(model, features, prices, dates):
    """Run the trained policy and record daily portfolio behavior."""
    env = TradingEnv(
        features,
        prices,
        initial_cash=INITIAL_CASH,
        transaction_cost=TRANSACTION_COST,
    )

    obs, _ = env.reset()

    equity_curve = [INITIAL_CASH]
    history = []
    trades = []

    done = False

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        action = int(action)

        previous_trade_count = env.trades
        previous_shares = env.shares

        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        equity = info["equity"]
        current_shares = info["shares"]

        exposure = (
            current_shares * prices[env.step_index] / equity
            if equity > 0 else 0.0
        )

        date = str(dates.iloc[env.step_index])
        execution_price = float(prices[env.step_index])

        equity_curve.append(equity)

        history.append({
            "date": date,
            "action": ACTION_NAMES[action],
            "equity": equity,
            "cash": info["cash"],
            "shares": current_shares,
            "exposure": exposure,
            "drawdown": info["drawdown"],
            "reward": reward,
        })

        # Record only actual position changes.
        if info["trades"] > previous_trade_count:
            if previous_shares <= 1e-10 and current_shares > 1e-10:
                trade_type = "buy"
            elif previous_shares > 1e-10 and current_shares <= 1e-10:
                trade_type = "sell"
            else:
                trade_type = "position_change"

            trades.append({
                "date": date,
                "action": trade_type,
                "price": execution_price,
                "equity": equity,
                "shares": current_shares,
                "exposure": exposure,
            })

    return equity_curve, info["trades"], history, trades


def evaluate():
    """Evaluate PPO and generate comparison reports and plots."""
    Path("results").mkdir(exist_ok=True)

    test = pd.read_csv("data/processed/test.csv")

    features = test[FEATURE_COLUMNS].to_numpy(dtype="float32")
    prices = test["Close"].to_numpy(dtype="float64")

    model = PPO.load("artifacts/ppo_trading")

    equity, trade_count, history, trades = run_policy(
        model,
        features,
        prices,
        test["Date"],
    )

    agent_metrics = calculate_metrics(equity, trade_count)

    # Calculate the first date PPO actually entered the market.
    history_df = pd.DataFrame(history)
    trades_df = pd.DataFrame(trades)

    invested_rows = history_df.index[
        history_df["exposure"] > 0
    ]

    if len(invested_rows) == 0:
        raise ValueError("PPO never entered a position.")

    entry_row = int(invested_rows[0])
    entry_price_index = entry_row + 1

    entry_price = float(prices[entry_price_index])
    entry_date = str(test["Date"].iloc[entry_price_index])

    # Benchmark 1: buy on the first executable test date.
    invested_value = INITIAL_CASH / (1 + TRANSACTION_COST)

    buy_hold = np.concatenate((
        [INITIAL_CASH],
        invested_value * prices[1:] / prices[1],
    ))

    # Benchmark 2: buy on the same date as the PPO agent.
    same_entry_buy_hold = np.full(
        len(prices),
        INITIAL_CASH,
        dtype=np.float64,
    )

    same_entry_buy_hold[entry_price_index:] = (
        invested_value
        * prices[entry_price_index:]
        / entry_price
    )

    baseline_metrics = calculate_metrics(buy_hold, 1)

    same_entry_metrics = calculate_metrics(
        same_entry_buy_hold,
        1,
    )

    report = {
        "agent": agent_metrics,
        "buy_and_hold": baseline_metrics,
        "same_entry_buy_and_hold": same_entry_metrics,
        "test_start": str(test["Date"].iloc[0]),
        "test_end": str(test["Date"].iloc[-1]),
        "ppo_entry_date": entry_date,
        "ppo_entry_price": entry_price,
        "transaction_cost": TRANSACTION_COST,
        "initial_cash": INITIAL_CASH,
        "action_mapping": ACTION_NAMES,
    }

    Path("results/evaluation.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    # Save daily position history and actual trades.
    history_df.to_csv(
        "results/position_history.csv",
        index=False,
    )

    trades_df.to_csv(
        "results/trades.csv",
        index=False,
    )

    # Save equity comparison.
    plt.figure(figsize=(12, 6))

    plt.plot(equity, label="PPO agent")
    plt.plot(buy_hold, label="Buy and hold")

    plt.plot(
        same_entry_buy_hold,
        label="Same-entry buy and hold",
        linestyle="--",
    )

    plt.title("PPO Trading Agent vs Buy-and-Hold Benchmarks")
    plt.xlabel("Trading day")
    plt.ylabel("Portfolio value ($)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        "results/equity_curve.png",
        dpi=150,
    )
    plt.close()

    # Save behavior analysis.
    _fig, axes = plt.subplots(
        2,
        1,
        figsize=(12, 8),
        sharex=True,
    )

    axes[0].plot(
        history_df["date"],
        history_df["equity"],
        label="PPO agent",
    )

    axes[0].plot(
        history_df["date"],
        same_entry_buy_hold[1:],
        label="Same-entry buy and hold",
        linestyle="--",
    )

    axes[0].set_title("Portfolio Equity")
    axes[0].set_ylabel("Equity ($)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(
        history_df["date"],
        history_df["exposure"],
        label="Market exposure",
    )

    axes[1].set_title("Agent Market Exposure")
    axes[1].set_ylabel("Exposure")
    axes[1].set_xlabel("Date")
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        "results/behavior_analysis.png",
        dpi=150,
    )
    plt.close()

    print("Evaluation complete.")
    print(json.dumps(report, indent=2))

    print("\nSaved files:")
    print("- results/evaluation.json")
    print("- results/equity_curve.png")
    print("- results/behavior_analysis.png")
    print("- results/position_history.csv")
    print("- results/trades.csv")

    print("\nExecuted trades:")

    if trades_df.empty:
        print("No trades executed.")
    else:
        print(trades_df.to_string(index=False))


if __name__ == "__main__":
    evaluate()

