from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.portfolio_risk import compute_log_returns, compute_portfolio_var_metrics


def _synthetic_prices(days: int = 400, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rets = rng.normal(loc=0.0005, scale=0.015, size=(days, 4))
    prices = 100.0 * np.exp(np.cumsum(rets, axis=0))
    idx = pd.bdate_range("2023-01-02", periods=days)
    return pd.DataFrame(prices, index=idx, columns=["AAPL", "MSFT", "TSLA", "GOOGL"])


def test_var_metrics_are_positive_and_backtest_is_calibrated() -> None:
    prices = _synthetic_prices(days=500, seed=42)
    log_r = compute_log_returns(prices)
    metrics = compute_portfolio_var_metrics(
        log_r,
        weights=[0.25, 0.25, 0.25, 0.25],
        confidence=0.95,
        investment=100_000.0,
    )

    assert metrics.normal_var_amount > 0
    assert metrics.student_t_var_amount > 0
    assert metrics.historical_var_amount > 0
    assert metrics.historical_es_pct >= metrics.historical_var_pct
    assert metrics.normal_es_pct >= metrics.normal_var_pct
    assert 0.02 <= metrics.historical_exception_rate <= 0.08
    assert -1.0 < metrics.max_drawdown <= 0.0


def test_invalid_weights_or_prices_raise_value_error() -> None:
    prices = _synthetic_prices(days=30)
    log_r = compute_log_returns(prices)

    with pytest.raises(ValueError):
        compute_portfolio_var_metrics(log_r, weights=[0.5, 0.5, 0.5, 0.5])
    with pytest.raises(ValueError):
        compute_log_returns(prices * -1.0)
