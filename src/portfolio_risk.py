from __future__ import annotations

from dataclasses import asdict, dataclass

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


@dataclass(frozen=True)
class KupiecTestResult:
    observations: int
    exceptions: int
    expected_rate: float
    observed_rate: float
    lr_pof: float
    p_value: float
    calibrated_at_5pct: bool


@dataclass(frozen=True)
class ChristoffersenTestResult:
    lr_ind: float
    p_value: float
    independent_at_5pct: bool


@dataclass(frozen=True)
class RiskRatios:
    annualized_return: float
    annualized_volatility: float
    sharpe_ratio: float
    sortino_ratio: float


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


def kupiec_pof_test(exceptions: pd.Series | np.ndarray, alpha: float = 0.05) -> KupiecTestResult:
    """
    Kupiec Proportion of Failures (POF) likelihood-ratio backtest for VaR coverage.
    Tests H0: observed exception rate == alpha.
    """
    exc = np.asarray(exceptions, dtype=bool)
    n = len(exc)
    if n == 0:
        raise ValueError("Exception series cannot be empty.")
    x = int(exc.sum())
    p_hat = x / n

    eps = 1e-12
    p0 = min(max(alpha, eps), 1.0 - eps)
    p1 = min(max(p_hat, eps), 1.0 - eps)

    ll_null = (n - x) * np.log(1.0 - p0) + x * np.log(p0)
    ll_alt = (n - x) * np.log(1.0 - p1) + x * np.log(p1)
    lr_pof = float(max(0.0, -2.0 * (ll_null - ll_alt)))
    p_val = float(stats.chi2.sf(lr_pof, df=1))

    return KupiecTestResult(
        observations=n,
        exceptions=x,
        expected_rate=alpha,
        observed_rate=p_hat,
        lr_pof=lr_pof,
        p_value=p_val,
        calibrated_at_5pct=p_val >= 0.05,
    )


def christoffersen_independence_test(
    exceptions: pd.Series | np.ndarray,
) -> ChristoffersenTestResult:
    """
    Christoffersen Markov independence test for VaR exception clustering.
    """
    exc = np.asarray(exceptions, dtype=int)
    if len(exc) < 2:
        raise ValueError("Need at least 2 observations for independence test.")

    prev_s, curr_s = exc[:-1], exc[1:]
    n00 = int(np.sum((prev_s == 0) & (curr_s == 0)))
    n01 = int(np.sum((prev_s == 0) & (curr_s == 1)))
    n10 = int(np.sum((prev_s == 1) & (curr_s == 0)))
    n11 = int(np.sum((prev_s == 1) & (curr_s == 1)))

    if (n01 + n11) == 0 or (n00 + n10) == 0:
        return ChristoffersenTestResult(lr_ind=0.0, p_value=1.0, independent_at_5pct=True)

    pi_all = (n01 + n11) / (n00 + n01 + n10 + n11)
    pi_01 = n01 / max(1, n00 + n01)
    pi_11 = n11 / max(1, n10 + n11)

    def _safe_term(count: int, prob: float) -> float:
        if count == 0:
            return 0.0
        return count * float(np.log(max(prob, 1e-12)))

    ll_ind = (
        _safe_term(n00 + n10, 1.0 - pi_all)
        + _safe_term(n01 + n11, pi_all)
    )
    ll_markov = (
        _safe_term(n00, 1.0 - pi_01)
        + _safe_term(n01, pi_01)
        + _safe_term(n10, 1.0 - pi_11)
        + _safe_term(n11, pi_11)
    )
    lr_ind = float(max(0.0, -2.0 * (ll_ind - ll_markov)))
    p_val = float(stats.chi2.sf(lr_ind, df=1))
    return ChristoffersenTestResult(
        lr_ind=lr_ind,
        p_value=p_val,
        independent_at_5pct=p_val >= 0.05,
    )


def compute_component_var(
    log_returns: pd.DataFrame,
    weights: np.ndarray | list[float],
    confidence: float = 0.95,
) -> pd.DataFrame:
    """Decompose parametric Normal portfolio VaR into marginal and component asset contributions."""
    w = np.asarray(weights, dtype=float)
    cov = log_returns.cov().values
    port_var = float(w @ cov @ w)
    port_vol = float(np.sqrt(port_var))
    z = float(stats.norm.ppf(confidence))

    marginal_vol = (cov @ w) / port_vol
    marginal_var = z * marginal_vol
    component_var = w * marginal_var
    total_var = float(component_var.sum())
    pct_contrib = (component_var / total_var) * 100.0 if total_var > 0 else np.zeros_like(w)

    return pd.DataFrame(
        {
            "ticker": list(log_returns.columns),
            "weight": w,
            "marginal_var_pct": marginal_var,
            "component_var_pct": component_var,
            "risk_contribution_pct": pct_contrib,
        }
    )


def compute_risk_ratios(
    port_returns: pd.Series,
    risk_free_annual: float = 0.0,
    trading_days: int = 252,
) -> RiskRatios:
    """Compute annualized return, volatility, Sharpe ratio, and Sortino ratio."""
    ann_ret = float(port_returns.mean() * trading_days)
    ann_vol = float(port_returns.std(ddof=1) * np.sqrt(trading_days))
    rf_daily = risk_free_annual / trading_days
    excess_daily = port_returns - rf_daily
    downside = np.minimum(excess_daily, 0.0)
    downside_dev = float(np.sqrt(np.mean(downside**2)) * np.sqrt(trading_days))

    sharpe = (ann_ret - risk_free_annual) / ann_vol if ann_vol > 0 else 0.0
    sortino = (ann_ret - risk_free_annual) / downside_dev if downside_dev > 0 else 0.0
    return RiskRatios(
        annualized_return=ann_ret,
        annualized_volatility=ann_vol,
        sharpe_ratio=float(sharpe),
        sortino_ratio=float(sortino),
    )


def summarize_portfolio_report(
    prices: pd.DataFrame,
    weights: list[float],
    confidence: float = 0.95,
    investment: float = 100_000.0,
) -> dict[str, object]:
    """Run full portfolio risk pipeline and return JSON-serializable report."""
    log_r = compute_log_returns(prices)
    w = np.asarray(weights, dtype=float)
    port_r = log_r.dot(w)

    metrics = compute_portfolio_var_metrics(
        log_r, weights=w, confidence=confidence, investment=investment
    )
    alpha = 1.0 - confidence
    kupiec_norm = kupiec_pof_test(port_r < -metrics.normal_var_pct, alpha=alpha)
    kupiec_hist = kupiec_pof_test(port_r < -metrics.historical_var_pct, alpha=alpha)
    christoffersen = christoffersen_independence_test(port_r < -metrics.historical_var_pct)
    ratios = compute_risk_ratios(port_r)
    comp_df = compute_component_var(log_r, weights=w, confidence=confidence)

    return {
        "tickers": list(log_r.columns),
        "observations": len(port_r),
        "confidence": confidence,
        "investment": investment,
        "var_metrics": asdict(metrics),
        "risk_ratios": asdict(ratios),
        "backtesting": {
            "kupiec_normal": asdict(kupiec_norm),
            "kupiec_historical": asdict(kupiec_hist),
            "christoffersen_independence": asdict(christoffersen),
        },
        "component_var": comp_df.to_dict(orient="records"),
    }
