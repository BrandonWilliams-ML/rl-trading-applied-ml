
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


def train(total_timesteps: int = 100_000, seed: int = 42):
    # Seed all random-number generators for reproducibility.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    train_df = pd.read_csv("data/processed/train.csv")

    x = train_df[FEATURE_COLUMNS].to_numpy(dtype="float32")
    prices = train_df["Close"].to_numpy(dtype="float64")

    env = TradingEnv(x, prices)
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
        tensorboard_log="results/tensorboard/",
        device="cpu",
    )

    model.learn(
        total_timesteps=total_timesteps,
        progress_bar=False,
    )

    Path("artifacts").mkdir(exist_ok=True)

    model.save("artifacts/ppo_trading")

    metadata = {
        "algorithm": "PPO",
        "policy": "MlpPolicy",
        "seed": seed,
        "total_timesteps": total_timesteps,
        "device": "cpu",
        "learning_rate": 3e-4,
        "n_steps": 1024,
        "batch_size": 64,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "feature_columns": FEATURE_COLUMNS,
        "observation_size": len(FEATURE_COLUMNS) + 2,
        "transaction_cost": 0.001,
        "initial_cash": 10000.0,
        "action_mapping": {
            "0": "hold",
            "1": "toggle_cash_or_long",
        },
    }

    Path("artifacts/model_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    print("Saved model and metadata under artifacts/")


if __name__ == "__main__":
    train()

