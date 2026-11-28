"""Evaluation metrics computed from daily portfolio equity."""
import numpy as np


def calculate_metrics(equity_curve, trades: int, periods_per_year: int = 252):
    equity = np.asarray(equity_curve, dtype=float)
    if len(equity) < 2 or (equity <= 0).any():
        raise ValueError("Equity curve must contain at least two positive values")
    returns = np.diff(equity) / equity[:-1]
    std = returns.std(ddof=1) if len(returns) > 1 else 0.0
    sharpe = float(np.sqrt(periods_per_year) * returns.mean() / std) if std > 0 else 0.0
    peaks = np.maximum.accumulate(equity)
    max_dd = float(np.max((peaks - equity) / peaks))
    total_return = float(equity[-1] / equity[0] - 1)
    years = max(len(returns) / periods_per_year, 1 / periods_per_year)
    cagr = float((equity[-1] / equity[0]) ** (1 / years) - 1)
    return {
        "initial_equity": float(equity[0]), "final_equity": float(equity[-1]),
        "total_return": total_return, "cagr": cagr, "annualized_sharpe": sharpe,
        "max_drawdown": max_dd, "trades": int(trades),
    }
