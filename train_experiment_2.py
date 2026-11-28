
"""Train PPO experiment 2 on the 2023 walk-forward fold.

Changes from baseline:
- n_steps: 2048
- gamma: 0.995
- ent_coef: 0.01

Trains five seeds and saves models and TensorBoard logs separately.
"""

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

from rl_trading.env import TradingEnv
from rl_trading.features import FEATURE_COLUMNS

# Experiment configuration
TEST_YEAR = 2023
SEEDS = [7, 21, 42, 84, 123]
TOTAL_TIMESTEPS = 100_000

INITIAL_CASH = 10_000.0
TRANSACTION_COST = 0.001

LEARNING_RATE = 3e-4
N_STEPS = 2048
BATCH_SIZE = 64
GAMMA = 0.995
GAE_LAMBDA = 0.95
CLIP_RANGE = 0.2
ENT_COEF = 0.01

OUTPUT_ROOT = Path("artifacts/ppo_experiment_2")
TENSORBOARD_ROOT = "results/tensorboard/ppo_experiment_2/"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_training_data():
    """Prepare expanding-window training data ending before 2023."""

    raw = pd.read_csv("data/raw/AAPL.csv")
    raw["Date"] = pd.to_datetime(raw["Date"])
    raw = raw.sort_values("Date").reset_index(drop=True)

    # Reuse the project's causal feature engineering.
    from rl_trading.features import make_features

    features = make_features(raw)

    combined = pd.concat(
        [
            raw[["Date", "Close"]].reset_index(drop=True),
            features.reset_index(drop=True),
        ],
        axis=1,
    )

    combined = combined.replace([np.inf, -np.inf], np.nan)
    combined = combined.dropna(subset=FEATURE_COLUMNS).reset_index(drop=True)

    train_df = combined[
        combined["Date"] < pd.Timestamp(f"{TEST_YEAR}-01-01")
    ].copy()

    if train_df.empty:
        raise ValueError("No training observations available.")

    # Fit standardization on training data only.
    means = train_df[FEATURE_COLUMNS].mean()
    stds = train_df[FEATURE_COLUMNS].std(ddof=0).replace(0, 1.0)

    train_df.loc[:, FEATURE_COLUMNS] = (
        train_df[FEATURE_COLUMNS] - means
    ) / stds

    print(f"Training observations: {len(train_df)}")
    print(
        f"Training period: "
        f"{train_df['Date'].iloc[0].date()} to "
        f"{train_df['Date'].iloc[-1].date()}"
    )

    return train_df, means, stds


def train_one_seed(train_df, seed, means, stds):
    print("\n" + "=" * 65)
    print(f"EXPERIMENT 2 — FOLD {TEST_YEAR} — SEED {seed}")
    print("=" * 65)

    set_seed(seed)

    x = train_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    prices = train_df["Close"].to_numpy(dtype=np.float64)

    env = TradingEnv(
        features=x,
        prices=prices,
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
        total_timesteps=TOTAL_TIMESTEPS,
        progress_bar=False,
        tb_log_name=f"fold_{TEST_YEAR}_seed_{seed}",
    )

    seed_dir = OUTPUT_ROOT / f"fold_{TEST_YEAR}" / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    model.save(str(seed_dir / "ppo_trading"))

    metadata = {
        "experiment": "ppo_experiment_2",
        "fold_year": TEST_YEAR,
        "seed": seed,
        "total_timesteps_requested": TOTAL_TIMESTEPS,
        "training_observations": len(train_df),
        "training_start": str(train_df["Date"].iloc[0].date()),
        "training_end": str(train_df["Date"].iloc[-1].date()),
        "algorithm": "PPO",
        "policy": "MlpPolicy",
        "learning_rate": LEARNING_RATE,
        "n_steps": N_STEPS,
        "batch_size": BATCH_SIZE,
        "gamma": GAMMA,
        "gae_lambda": GAE_LAMBDA,
        "clip_range": CLIP_RANGE,
        "ent_coef": ENT_COEF,
        "initial_cash": INITIAL_CASH,
        "transaction_cost": TRANSACTION_COST,
        "feature_columns": FEATURE_COLUMNS,
        "action_mapping": {
            "0": "hold",
            "1": "toggle_cash_or_long",
        },
    }

    (seed_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    scaler = {
        "feature_columns": FEATURE_COLUMNS,
        "means": means.to_dict(),
        "stds": stds.to_dict(),
    }

    (seed_dir / "scaler.json").write_text(
        json.dumps(scaler, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Saved model: {seed_dir / 'ppo_trading.zip'}")


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    train_df, means, stds = prepare_training_data()

    for seed in SEEDS:
        train_one_seed(train_df, seed, means, stds)

    print("\nExperiment 2 training completed.")
    print(f"Models saved under: {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()

