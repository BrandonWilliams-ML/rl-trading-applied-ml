
import json
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from rl_trading.continuous_env import ContinuousTradingEnv
from rl_trading.features import FEATURE_COLUMNS
from rl_trading.metrics import calculate_metrics

SEEDS = [7, 21, 42, 84, 123]

INITIAL_CASH = 10_000.0
TRANSACTION_COST = 0.001

MODEL_ROOT = Path("artifacts/ppo_experiment_3")
RESULTS_ROOT = Path("results/ppo_experiment_3")


def evaluate(model, features, prices, seed):
    env = ContinuousTradingEnv(
        features,
        prices,
        initial_cash=INITIAL_CASH,
        transaction_cost=TRANSACTION_COST,
    )

    obs, _ = env.reset(seed=seed)

    actions = []
    exposures = []
    equities = []

    terminated = False

    while not terminated:
        action, _ = model.predict(obs, deterministic=True)
        obs, _reward, terminated, _truncated, info = env.step(action)

        actions.append(float(np.asarray(action).reshape(-1)[0]))
        exposures.append(info["exposure"])
        equities.append(info["equity"])

    metrics = calculate_metrics(env.equity_curve, env.trades)

    metrics.update({
        "seed": seed,
        "average_exposure": float(np.mean(exposures)),
        "median_exposure": float(np.median(exposures)),
        "maximum_exposure": float(np.max(exposures)),
        "average_target_exposure": float(np.mean(actions)),
        "trades": env.trades,
    })

    return metrics, env.equity_curve, exposures, actions


def main():
    df = pd.read_csv("data/processed/test.csv")

    features = df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    prices = df["Close"].to_numpy(dtype=np.float64)

    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

    all_results = []

    for seed in SEEDS:
        print(f"Evaluating seed {seed}")

        model_path = MODEL_ROOT / f"seed_{seed}" / "ppo_trading.zip"
        model = PPO.load(model_path)

        metrics, equity, exposures, actions = evaluate(
            model, features, prices, seed
        )

        all_results.append(metrics)

        seed_dir = RESULTS_ROOT / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)

        pd.DataFrame({
            "date": df["Date"].iloc[1:].to_numpy(),
            "equity": equity[1:],
            "exposure": exposures,
            "target_exposure": actions,
        }).to_csv(seed_dir / "history.csv", index=False)

        with open(seed_dir / "evaluation.json", "w") as f:
            json.dump(metrics, f, indent=4)

        print(json.dumps(metrics, indent=2))

    results = pd.DataFrame(all_results)
    results.to_csv(
        RESULTS_ROOT / "experiment_3_evaluation.csv",
        index=False,
    )

    with open(RESULTS_ROOT / "experiment_3_evaluation.json", "w") as f:
        json.dump(all_results, f, indent=4)

    print("\nExperiment 3 results")
    print(results.to_string(index=False))

    print("\nAggregate statistics")
    for column in [
        "total_return",
        "annualized_sharpe",
        "max_drawdown",
        "average_exposure",
        "trades",
    ]:
        print(
            f"{column}: "
            f"mean={results[column].mean():.4f}, "
            f"median={results[column].median():.4f}"
        )


if __name__ == "__main__":
    main()

