
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

from rl_trading.continuous_env import ContinuousTradingEnv
from rl_trading.features import FEATURE_COLUMNS

SEEDS = [7, 21, 42, 84, 123]
TOTAL_TIMESTEPS = 100_000
INITIAL_CASH = 10_000.0
TRANSACTION_COST = 0.001

OUTPUT_ROOT = Path("artifacts/ppo_experiment_3")
TENSORBOARD_ROOT = "results/tensorboard/ppo_experiment_3"

DATA_PATH = Path("data/processed/train.csv")


def main():
    df = pd.read_csv(DATA_PATH)

    features = df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    prices = df["Close"].to_numpy(dtype=np.float64)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    for seed in SEEDS:
        print(f"\nTraining Experiment 3 — seed {seed}")

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        env = ContinuousTradingEnv(
            features,
            prices,
            initial_cash=INITIAL_CASH,
            transaction_cost=TRANSACTION_COST,
        )

        if seed == SEEDS[0]:
            check_env(env, warn=True)

        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            gamma=0.995,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
            verbose=1,
            seed=seed,
            tensorboard_log=TENSORBOARD_ROOT,
            device="cpu",
        )

        model.learn(
            total_timesteps=TOTAL_TIMESTEPS,
            tb_log_name=f"ppo_seed_{seed}",
        )

        seed_dir = OUTPUT_ROOT / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)

        model.save(seed_dir / "ppo_trading")

        metadata = {
            "seed": seed,
            "total_timesteps": TOTAL_TIMESTEPS,
            "action_space": "continuous_target_exposure_0_to_1",
            "learning_rate": 3e-4,
            "n_steps": 2048,
            "batch_size": 64,
            "gamma": 0.995,
            "gae_lambda": 0.95,
            "clip_range": 0.2,
            "ent_coef": 0.01,
            "transaction_cost": TRANSACTION_COST,
            "initial_cash": INITIAL_CASH,
        }

        with open(seed_dir / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=4)

        print(f"Saved seed {seed} model.")

    print("\nExperiment 3 training complete.")


if __name__ == "__main__":
    main()

