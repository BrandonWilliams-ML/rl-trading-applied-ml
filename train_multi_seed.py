
"""Train independent PPO agents using multiple random seeds."""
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

OUTPUT_DIR = Path("artifacts/multi_seed")
TENSORBOARD_DIR = "results/tensorboard/multi_seed/"


def set_random_seeds(seed: int):
    """Seed the random-number generators used by the experiment."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_seed(
    features: np.ndarray,
    prices: np.ndarray,
    seed: int,
):
    """Train and save one independent PPO model."""
    print("\n" + "=" * 60)
    print(f"Training PPO with seed {seed}")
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
        ent_coef=0.0,
        verbose=1,
        seed=seed,
        tensorboard_log=TENSORBOARD_DIR,
        device="cpu",
    )

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        progress_bar=False,
        tb_log_name=f"ppo_seed_{seed}",
    )

    seed_dir = OUTPUT_DIR / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    model_path = seed_dir / "ppo_trading"
    model.save(str(model_path))

    metadata = {
        "algorithm": "PPO",
        "policy": "MlpPolicy",
        "seed": seed,
        "total_timesteps": TOTAL_TIMESTEPS,
        "device": "cpu",
        "learning_rate": 3e-4,
        "n_steps": 1024,
        "batch_size": 64,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "ent_coef": 0.0,
        "feature_columns": FEATURE_COLUMNS,
        "observation_size": len(FEATURE_COLUMNS) + 2,
        "transaction_cost": TRANSACTION_COST,
        "initial_cash": INITIAL_CASH,
        "action_mapping": {
            "0": "hold",
            "1": "toggle_cash_or_long",
        },
    }

    metadata_path = seed_dir / "model_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Saved model: {model_path}.zip")
    print(f"Saved metadata: {metadata_path}")


def main():
    """Train all requested random-seed experiments."""
    train_df = pd.read_csv("data/processed/train.csv")

    features = train_df[FEATURE_COLUMNS].to_numpy(dtype="float32")
    prices = train_df["Close"].to_numpy(dtype="float64")

    print("Multi-seed PPO experiment")
    print(f"Seeds: {SEEDS}")
    print(f"Training timesteps per seed: {TOTAL_TIMESTEPS}")
    print(f"Training observations: {len(train_df)}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for seed in SEEDS:
        train_one_seed(features, prices, seed)

    experiment_metadata = {
        "seeds": SEEDS,
        "total_timesteps_per_seed": TOTAL_TIMESTEPS,
        "training_observations": len(train_df),
        "feature_columns": FEATURE_COLUMNS,
        "model_directory": str(OUTPUT_DIR),
    }

    (OUTPUT_DIR / "experiment_metadata.json").write_text(
        json.dumps(experiment_metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("All multi-seed training runs completed.")
    print(f"Models saved under: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()

