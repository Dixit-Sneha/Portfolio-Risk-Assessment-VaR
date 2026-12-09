from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class VarMetrics:
    normal_var_pct: float
    student_t_var_pct: float
    historical_var_pct: float
    normal_var_amount: float
    student_t_var_amount: float
    historical_var_amount: float
    historical_es_pct: float
    normal_es_pct: float
    normal_exception_rate: float
    historical_exception_rate: float
    max_drawdown: float


def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute daily log returns ln(P_t / P_{t-1}) dropping initial NaN row."""
    if prices.empty:
        raise ValueError("Price DataFrame cannot be empty.")
    if (prices <= 0).any().any():
        raise ValueError("Prices must be strictly positive to compute log returns.")
    return np.log(prices / prices.shift(1)).dropna()


def compute_portfolio_var_metrics(
    log_returns: pd.DataFrame,
    weights: np.ndarray | list[float],
    confidence: float = 0.95,
    investment: float = 100_000.0,
) -> VarMetrics:
    """Compute parametric (Normal, Student-t) and historical VaR, ES, and backtest rates."""
    w = np.asarray(weights, dtype=float)
    if w.ndim != 1 or len(w) != log_returns.shape[1]:
        raise ValueError("Weights length must match number of asset columns.")
    if not np.isclose(w.sum(), 1.0, atol=1e-6):
        raise ValueError("Portfolio weights must sum to 1.0.")
    if not (0.5 < confidence < 1.0):
        raise ValueError("Confidence level must be in (0.5, 1.0).")

    port_r = log_returns.dot(w)
    alpha = 1.0 - confidence

    mu_norm = float(port_r.mean())
    sigma_norm = float(port_r.std(ddof=1))
    z_low = float(stats.norm.ppf(alpha))
    z_high = float(stats.norm.ppf(confidence))

    normal_var_pct = max(0.0, -(mu_norm + z_low * sigma_norm))

    df_t, mu_t, sigma_t = stats.t.fit(port_r.values)
    t_crit = float(stats.t.ppf(alpha, df_t))
    student_t_var_pct = max(0.0, -(float(mu_t) + t_crit * float(sigma_t)))

    q_alpha = float(np.percentile(port_r.values, 100.0 * alpha))
    historical_var_pct = max(0.0, -q_alpha)

    tail = port_r[port_r <= q_alpha]
    historical_es_pct = float(-tail.mean()) if len(tail) > 0 else historical_var_pct
    normal_es_pct = float(-(mu_norm - sigma_norm * stats.norm.pdf(z_high) / alpha))

    normal_exception_rate = float((port_r < -normal_var_pct).mean())
    historical_exception_rate = float((port_r < -historical_var_pct).mean())

    cum_growth = np.exp(port_r.cumsum())
    rolling_peak = cum_growth.cummax()
    drawdown = (cum_growth - rolling_peak) / rolling_peak
    max_drawdown = float(drawdown.min())

    return VarMetrics(
        normal_var_pct=normal_var_pct,
        student_t_var_pct=student_t_var_pct,
        historical_var_pct=historical_var_pct,
        normal_var_amount=normal_var_pct * investment,
        student_t_var_amount=student_t_var_pct * investment,
        historical_var_amount=historical_var_pct * investment,
        historical_es_pct=historical_es_pct,
        normal_es_pct=normal_es_pct,
        normal_exception_rate=normal_exception_rate,
        historical_exception_rate=historical_exception_rate,
        max_drawdown=max_drawdown,
    )
