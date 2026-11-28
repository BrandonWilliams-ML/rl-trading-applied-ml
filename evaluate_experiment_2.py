
"""Evaluate PPO Experiment 2 on the 2023 walk-forward test fold."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from rl_trading.features import FEATURE_COLUMNS
from walk_forward import (
    create_fold_data,
    evaluate_model,
    load_feature_data,
)

TEST_YEAR = 2023
SEEDS = [7, 21, 42, 84, 123]

MODEL_ROOT = Path("artifacts/ppo_experiment_2")
RESULTS_ROOT = Path("results/ppo_experiment_2")


def evaluate_one_seed(test_df, seed):
    print("\n" + "=" * 65)
    print(f"EXPERIMENT 2 — FOLD {TEST_YEAR} — SEED {seed}")
    print("=" * 65)

    model_path = (
        MODEL_ROOT
        / f"fold_{TEST_YEAR}"
        / f"seed_{seed}"
        / "ppo_trading.zip"
    )

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    model = PPO.load(str(model_path), device="cpu")

    test_features = test_df[FEATURE_COLUMNS].to_numpy(
        dtype=np.float32
    )

    test_prices = test_df["Close"].to_numpy(
        dtype=np.float64
    )

    test_dates = (
        test_df["Date"]
        .dt.strftime("%Y-%m-%d")
        .tolist()
    )

    evaluation = evaluate_model(
        model=model,
        features=test_features,
        prices=test_prices,
        dates=test_dates,
        seed=seed,
    )

    summary = {
        "experiment": "ppo_experiment_2",
        "fold_year": TEST_YEAR,
        "seed": seed,
        "test_start": test_dates[0],
        "test_end": test_dates[-1],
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
        "hyperparameters": {
            "learning_rate": 3e-4,
            "n_steps": 2048,
            "batch_size": 64,
            "gamma": 0.995,
            "gae_lambda": 0.95,
            "clip_range": 0.2,
            "ent_coef": 0.01,
        },
    }

    result_dir = RESULTS_ROOT / f"fold_{TEST_YEAR}" / f"seed_{seed}"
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
        f"Return:     {summary['agent']['total_return']:.2%}\n"
        f"Sharpe:     {summary['agent']['annualized_sharpe']:.3f}\n"
        f"Drawdown:   {summary['agent']['max_drawdown']:.2%}\n"
        f"Trades:     {summary['agent']['trades']}\n"
        f"Entry date: {summary['ppo_entry_date']}"
    )

    return summary


def main():
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

    print("Loading raw data and preparing the 2023 fold...")

    prepared = load_feature_data()
    train_df, test_df, scaler = create_fold_data(
        prepared,
        TEST_YEAR,
    )

    print(f"Training observations: {len(train_df)}")
    print(f"Testing observations:  {len(test_df)}")
    print(
        f"Test period: {test_df['Date'].iloc[0].date()} "
        f"to {test_df['Date'].iloc[-1].date()}"
    )

    # Confirm that the evaluation scaler matches the one
    # saved during Experiment 2 training.
    scaler_path = (
        MODEL_ROOT
        / f"fold_{TEST_YEAR}"
        / f"seed_{SEEDS[0]}"
        / "scaler.json"
    )

    saved_scaler = json.loads(scaler_path.read_text())

    if saved_scaler["feature_columns"] != FEATURE_COLUMNS:
        raise ValueError("Feature columns do not match training scaler.")

    if not np.allclose(
        [saved_scaler["means"][c] for c in FEATURE_COLUMNS],
        [scaler["mean"][c] for c in FEATURE_COLUMNS],
    ):
        raise ValueError("Training and evaluation scaler means differ.")

    if not np.allclose(
        [saved_scaler["stds"][c] for c in FEATURE_COLUMNS],
        [scaler["scale"][c] for c in FEATURE_COLUMNS],
    ):
        raise ValueError("Training and evaluation scaler scales differ.")

    summaries = []

    for seed in SEEDS:
        summaries.append(
            evaluate_one_seed(test_df, seed)
        )

    # Save consolidated results.
    rows = []

    for result in summaries:
        rows.append({
            "fold_year": result["fold_year"],
            "seed": result["seed"],
            "agent_return": result["agent"]["total_return"],
            "agent_cagr": result["agent"]["cagr"],
            "agent_sharpe": result["agent"]["annualized_sharpe"],
            "agent_max_drawdown": result["agent"]["max_drawdown"],
            "agent_trades": result["agent"]["trades"],
            "buy_hold_return": result["buy_and_hold"]["total_return"],
            "same_entry_return": (
                result["same_entry_buy_and_hold"]["total_return"]
                if result["same_entry_buy_and_hold"] is not None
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

    results_df = pd.DataFrame(rows)

    results_df.to_csv(
        RESULTS_ROOT / "experiment_2_evaluation.csv",
        index=False,
    )

    (RESULTS_ROOT / "experiment_2_evaluation.json").write_text(
        json.dumps(summaries, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("EXPERIMENT 2 — CONSOLIDATED RESULTS")
    print("=" * 65)

    print(
        results_df[
            [
                "seed",
                "agent_return",
                "agent_sharpe",
                "agent_max_drawdown",
                "agent_trades",
                "excess_return_vs_buy_hold",
            ]
        ].to_string(index=False)
    )

    print("\nMean agent return:", f"{results_df['agent_return'].mean():.2%}")
    print("Median agent return:", f"{results_df['agent_return'].median():.2%}")
    print("Mean Sharpe:", f"{results_df['agent_sharpe'].mean():.3f}")
    print(
        "Mean max drawdown:",
        f"{results_df['agent_max_drawdown'].mean():.2%}",
    )
    print("Mean trades:", f"{results_df['agent_trades'].mean():.2f}")

    print(f"\nResults saved under: {RESULTS_ROOT}")


if __name__ == "__main__":
    main()

