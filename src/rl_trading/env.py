
"""A long-only, single-asset Gymnasium environment with transaction costs."""
from __future__ import annotations

from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class TradingEnv(gym.Env):
    metadata: ClassVar[dict] = {"render_modes": []}

    def __init__(
        self,
        features,
        prices,
        initial_cash: float = 10_000.0,
        transaction_cost: float = 0.001,
    ):
        super().__init__()

        self.features = np.asarray(features, dtype=np.float32)
        self.prices = np.asarray(prices, dtype=np.float64)

        if self.features.ndim != 2 or len(self.features) != len(self.prices):
            raise ValueError("features must be 2-D and aligned one-to-one with prices")

        if len(self.prices) < 2 or not np.isfinite(self.features).all():
            raise ValueError("Need at least two rows of finite features")

        if (self.prices <= 0).any() or not np.isfinite(self.prices).all():
            raise ValueError("Prices must be finite and positive")

        if initial_cash <= 0 or not 0 <= transaction_cost < 1:
            raise ValueError("Invalid initial_cash or transaction_cost")

        self.initial_cash = float(initial_cash)
        self.transaction_cost = float(transaction_cost)

        # 0 = hold current position, 1 = toggle between cash and long.
        self.action_space = spaces.Discrete(2)

        # Market features + current exposure + cash fraction.
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.features.shape[1] + 2,),
            dtype=np.float32,
        )

        self.reset()

    def _equity(self):
        return self.cash + self.shares * self.prices[self.step_index]

    def _observation(self):
        equity = self._equity()

        exposure = (
            self.shares * self.prices[self.step_index]
        ) / max(equity, 1e-12)

        cash_fraction = self.cash / max(equity, 1e-12)

        return np.concatenate(
            [
                self.features[self.step_index],
                np.array([exposure, cash_fraction], dtype=np.float32),
            ]
        ).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.step_index = 0
        self.cash = self.initial_cash
        self.shares = 0.0
        self.equity = self.initial_cash
        self.peak_equity = self.initial_cash
        self.max_drawdown = 0.0
        self.trades = 0

        return self._observation(), {"equity": self.equity}

    def step(self, action):
        if self.step_index >= len(self.prices) - 1:
            raise RuntimeError("Episode has ended. Call reset() before step().")

        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")

        # Observe today's features; execute at the next trading day's close.
        self.step_index += 1
        execution_price = self.prices[self.step_index]

        equity_before = self.cash + self.shares * execution_price

        target_shares = self.shares

        # 0 = hold current position.
        # 1 = buy if in cash; sell if currently long.
        if int(action) == 1:
            if self.shares == 0:
                # Reserve enough cash to pay the purchase transaction fee.
                target_shares = (
                    self.cash
                    / (execution_price * (1 + self.transaction_cost))
                )
            else:
                target_shares = 0.0

        delta = target_shares - self.shares
        traded_notional = abs(delta) * execution_price
        fee = traded_notional * self.transaction_cost

        self.cash -= delta * execution_price + fee
        self.shares = target_shares

        if abs(delta) > 1e-10:
            self.trades += 1

        self.equity = self.cash + self.shares * execution_price

        reward = float(
            np.log(
                max(self.equity, 1e-12)
                / max(equity_before, 1e-12)
            )
        )

        self.peak_equity = max(self.peak_equity, self.equity)

        drawdown = (
            self.peak_equity - self.equity
        ) / self.peak_equity

        self.max_drawdown = max(
            self.max_drawdown,
            float(drawdown),
        )

        terminated = self.step_index >= len(self.prices) - 1

        obs = self._observation()

        info = {
            "equity": float(self.equity),
            "cash": float(self.cash),
            "shares": float(self.shares),
            "drawdown": float(drawdown),
            "trades": self.trades,
        }

        return obs, reward, terminated, False, info

