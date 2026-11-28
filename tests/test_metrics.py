from rl_trading.metrics import calculate_metrics


def test_metrics_for_flat_equity():
    result = calculate_metrics([100, 100, 100], trades=0)
    assert result["total_return"] == 0
    assert result["max_drawdown"] == 0
    assert result["annualized_sharpe"] == 0
