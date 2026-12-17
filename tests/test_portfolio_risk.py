from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import pytest

from src.cli import main as cli_main
from src.portfolio_risk import (
    christoffersen_independence_test,
    compute_component_var,
    compute_log_returns,
    compute_portfolio_var_metrics,
    compute_risk_ratios,
    kupiec_pof_test,
)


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


def test_kupiec_and_christoffersen_tests() -> None:
    calibrated = np.array([i % 20 == 0 for i in range(500)])
    k_ok = kupiec_pof_test(calibrated, alpha=0.05)
    assert k_ok.calibrated_at_5pct is True
    assert k_ok.p_value > 0.05

    miscalibrated = np.array([True] * 100 + [False] * 400)
    k_bad = kupiec_pof_test(miscalibrated, alpha=0.05)
    assert k_bad.calibrated_at_5pct is False

    c_ind = christoffersen_independence_test(calibrated)
    assert c_ind.independent_at_5pct is True


def test_component_var_sums_to_100_percent_and_risk_ratios() -> None:
    prices = _synthetic_prices(days=300, seed=11)
    log_r = compute_log_returns(prices)
    weights = [0.25, 0.25, 0.25, 0.25]
    comp = compute_component_var(log_r, weights=weights, confidence=0.95)
    assert comp["risk_contribution_pct"].sum() == pytest.approx(100.0, abs=1e-6)

    ratios = compute_risk_ratios(log_r.dot(weights))
    assert ratios.annualized_volatility > 0
    assert np.isfinite(ratios.sharpe_ratio)
    assert np.isfinite(ratios.sortino_ratio)


def test_cli_offline_csv_generates_reports(tmp_path: pathlib.Path) -> None:
    prices = _synthetic_prices(days=250, seed=99)
    csv_file = tmp_path / "prices.csv"
    prices.to_csv(csv_file)
    out_dir = tmp_path / "out"
    vis_dir = tmp_path / "visuals"

    exit_code = cli_main(
        [
            "--csv",
            str(csv_file),
            "--currency",
            "USD",
            "--output-dir",
            str(out_dir),
            "--visuals-dir",
            str(vis_dir),
        ]
    )
    assert exit_code == 0
    report_path = out_dir / "var_report.json"
    comp_path = out_dir / "component_var.csv"
    assert report_path.exists()
    assert comp_path.exists()
    assert (vis_dir / "rolling_var_and_drawdown.png").exists()
    assert (vis_dir / "return_distribution_fit.png").exists()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["observations"] == 249
    assert report["currency"] == "USD"
    assert "kupiec_normal" in report["backtesting"]


def test_invalid_weights_or_prices_raise_value_error() -> None:
    prices = _synthetic_prices(days=30)
    log_r = compute_log_returns(prices)

    with pytest.raises(ValueError):
        compute_portfolio_var_metrics(log_r, weights=[0.5, 0.5, 0.5, 0.5])
    with pytest.raises(ValueError):
        compute_log_returns(prices * -1.0)
