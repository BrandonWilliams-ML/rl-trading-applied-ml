
"""Controlled PPO experiment testing an entropy bonus."""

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

SEEDS = [7, 21, 42, 84, 123]
TOTAL_TIMESTEPS = 100_000

INITIAL_CASH = 10_000.0
TRANSACTION_COST = 0.001

ENT_COEF = 0.01

OUTPUT_DIR = Path("artifacts/entropy_experiment")
TENSORBOARD_DIR = "results/tensorboard/entropy_experiment/"


def set_random_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_seed(features, prices, seed):
    print("\n" + "=" * 60)
    print(f"Training entropy experiment with seed {seed}")
    print("=" * 60)

    set_random_seeds(seed)

    env = TradingEnv(
        features,
        prices,
        initial_cash=INITIAL_CASH,
        transaction_cost=TRANSACTION_COST,
    )

    check_env(env, warn=True)

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=64,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=ENT_COEF,
        verbose=1,
        seed=seed,
        tensorboard_log=TENSORBOARD_DIR,
        device="cpu",
    )

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        progress_bar=False,
        tb_log_name=f"ppo_entropy_{seed}",
    )

    seed_dir = OUTPUT_DIR / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    model.save(str(seed_dir / "ppo_trading"))

    metadata = {
        "algorithm": "PPO",
        "seed": seed,
        "total_timesteps": TOTAL_TIMESTEPS,
        "learning_rate": 3e-4,
        "n_steps": 1024,
        "batch_size": 64,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "ent_coef": ENT_COEF,
        "feature_columns": FEATURE_COLUMNS,
        "observation_size": len(FEATURE_COLUMNS) + 2,
        "transaction_cost": TRANSACTION_COST,
        "initial_cash": INITIAL_CASH,
        "action_mapping": {
            "0": "hold",
            "1": "toggle_cash_or_long",
        },
    }

    (seed_dir / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Saved model under {seed_dir}")


def main():
    train_df = pd.read_csv("data/processed/train.csv")

    features = train_df[FEATURE_COLUMNS].to_numpy(dtype="float32")
    prices = train_df["Close"].to_numpy(dtype="float64")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for seed in SEEDS:
        train_one_seed(features, prices, seed)

    experiment_metadata = {
        "experiment": "entropy_coefficient_comparison",
        "seeds": SEEDS,
        "total_timesteps_per_seed": TOTAL_TIMESTEPS,
        "entropy_coefficient": ENT_COEF,
        "training_observations": len(train_df),
        "feature_columns": FEATURE_COLUMNS,
    }

    (OUTPUT_DIR / "experiment_metadata.json").write_text(
        json.dumps(experiment_metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\nAll entropy experiment runs completed.")


if __name__ == "__main__":
    main()

