
"""Continuous trading environment with volatility-adjusted rewards."""
from __future__ import annotations

from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class RiskAdjustedTradingEnv(gym.Env):
    """Long-only continuous position sizing with risk-adjusted rewards."""

    metadata: ClassVar[dict] = {"render_modes": []}

    def __init__(
        self,
        features,
        prices,
        initial_cash: float = 10_000.0,
        transaction_cost: float = 0.001,
        risk_penalty: float = 0.1,
        volatility_window: int = 20,
    ):
        super().__init__()

        self.features = np.asarray(features, dtype=np.float32)
        self.prices = np.asarray(prices, dtype=np.float64)
        self.initial_cash = float(initial_cash)
        self.transaction_cost = float(transaction_cost)
        self.risk_penalty = float(risk_penalty)
        self.volatility_window = int(volatility_window)

        if len(self.features) != len(self.prices):
            raise ValueError("Features and prices must have equal lengths")
        if len(self.prices) < 2:
            raise ValueError("At least two prices are required")
        if not np.isfinite(self.features).all():
            raise ValueError("Features must be finite")
        if not np.isfinite(self.prices).all() or (self.prices <= 0).any():
            raise ValueError("Prices must be finite and positive")
        if self.initial_cash <= 0 or self.transaction_cost < 0:
            raise ValueError("Invalid cash or transaction cost")
        if self.risk_penalty < 0 or self.volatility_window < 2:
            raise ValueError("Invalid risk penalty or volatility window")

        self.n_features = self.features.shape[1]

        self.action_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(1,),
            dtype=np.float32,
        )

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.n_features + 2,),
            dtype=np.float32,
        )

        self.reset()

    def _get_observation(self):
        price = self.prices[self.current_step]
        exposure = self.shares * price / self.equity
        cash_fraction = self.cash / self.equity

        return np.concatenate([
            self.features[self.current_step],
            np.array([exposure, cash_fraction], dtype=np.float32),
        ]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.current_step = 0
        self.cash = self.initial_cash
        self.shares = 0.0
        self.equity = self.initial_cash
        self.trades = 0
        self.equity_curve = [self.initial_cash]
        self.portfolio_returns = []

        return self._get_observation(), {}

    def step(self, action):
        target_exposure = float(
            np.clip(np.asarray(action).reshape(-1)[0], 0.0, 1.0)
        )

        self.current_step += 1
        price = self.prices[self.current_step]

        equity_before = self.cash + self.shares * price

        if equity_before <= 0:
            raise RuntimeError("Portfolio equity became non-positive")

        target_value = equity_before * target_exposure
        current_value = self.shares * price
        trade_value = target_value - current_value

        if abs(trade_value) > 1e-8:
            if trade_value > 0:
                affordable_value = min(
                    trade_value,
                    self.cash / (1.0 + self.transaction_cost),
                )
                fee = affordable_value * self.transaction_cost
                self.cash -= affordable_value + fee
                self.shares += affordable_value / price
            else:
                sell_value = min(-trade_value, current_value)
                fee = sell_value * self.transaction_cost
                self.cash += sell_value - fee
                self.shares -= sell_value / price

            self.trades += 1

        self.equity = self.cash + self.shares * price

        if self.equity <= 0:
            raise RuntimeError("Portfolio equity became non-positive")

        portfolio_return = self.equity / equity_before - 1.0
        self.portfolio_returns.append(portfolio_return)

        recent_returns = self.portfolio_returns[-self.volatility_window:]
        volatility = (
            float(np.std(recent_returns, ddof=1))
            if len(recent_returns) > 1 else 0.0
        )

        base_reward = float(np.log(self.equity / equity_before))
        reward = base_reward - self.risk_penalty * volatility

        self.equity_curve.append(self.equity)

        terminated = self.current_step >= len(self.prices) - 1
        truncated = False

        info = {
            "equity": self.equity,
            "exposure": self.shares * price / self.equity,
            "cash": self.cash,
            "trades": self.trades,
            "target_exposure": target_exposure,
            "portfolio_return": portfolio_return,
            "volatility": volatility,
            "base_reward": base_reward,
            "reward": reward,
        }

        return self._get_observation(), reward, terminated, truncated, info

