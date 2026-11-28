import numpy as np
from gymnasium.utils.env_checker import check_env

from rl_trading.env import TradingEnv


def make_env():
    x = np.zeros((20, 7), dtype=np.float32)
    p = np.linspace(100, 110, 20)
    return TradingEnv(x, p)


def test_gymnasium_contract():
    check_env(make_env(), skip_render_check=True)


def test_observation_shape_and_terminal_step():
    env = make_env()
    obs, _ = env.reset()
    assert obs.shape == (9,)
    done = False
    steps = 0
    while not done:
        obs, reward, done, truncated, info = env.step(1)
        assert np.isfinite(obs).all()
        assert np.isfinite(reward)
        assert not truncated
        steps += 1
    assert steps == 19
    assert info["equity"] > 0


def test_transaction_cost_reduces_initial_buy_equity():
    env = make_env()
    env.step(1)
    assert env.cash < 0.01
    assert env.equity < env.initial_cash
