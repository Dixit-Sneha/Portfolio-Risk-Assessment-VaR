from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from pandas_datareader import data as pdr
from scipy import stats

from src.portfolio_risk import compute_log_returns, summarize_portfolio_report


def load_prices(
    tickers: list[str],
    start: str,
    end: str,
    csv_path: str | None = None,
) -> pd.DataFrame:
    """Load closing prices from a local CSV file or fetch via yfinance/stooq."""
    if csv_path:
        df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
        return df[tickers].dropna(how="all").ffill().bfill()

    prices = pd.DataFrame()
    for ticker in tickers:
        try:
            hist = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=True)
            if hist.empty:
                raise ValueError(f"Empty history for {ticker}")
            hist.index = pd.to_datetime(hist.index).tz_localize(None)
            prices[ticker] = hist["Close"]
        except Exception:
            fallback = pdr.DataReader(ticker, "stooq", start, end).sort_index()
            prices[ticker] = fallback["Close"]

    return prices.dropna(how="all").ffill().bfill()


def export_visuals(
    prices: pd.DataFrame,
    weights: list[float],
    report: dict,
    visuals_dir: Path,
    confidence: float = 0.95,
) -> None:
    """Save Rolling 60D VaR/Drawdown and Normal vs Student-t return distribution figures."""
    visuals_dir.mkdir(parents=True, exist_ok=True)
    log_r = compute_log_returns(prices)
    port_r = log_r.dot(np.asarray(weights, dtype=float))
    vm = report["var_metrics"]

    # 1. Rolling 60-Day Historical VaR & Cumulative Drawdown
    cum_growth = np.exp(port_r.cumsum())
    drawdown = (cum_growth / cum_growth.cummax() - 1.0) * 100.0
    rolling_var = (
        -port_r.rolling(60).quantile(1.0 - confidence) * 100.0
    ).dropna()

    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.2), dpi=150, sharex=True)
    axes[0].plot(rolling_var.index, rolling_var.values, color="#171715", linewidth=1.4, label="Rolling 60D Hist. VaR (%)")
    axes[0].axhline(vm["normal_var_pct"] * 100.0, color="#a8432a", linestyle="--", label=f"Static Normal VaR ({vm['normal_var_pct']*100:.2f}%)")
    axes[0].set_title(f"Rolling 60-Day {int(confidence * 100)}% Historical VaR vs Static Normal VaR")
    axes[0].set_ylabel("Daily Loss Threshold (%)")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].fill_between(drawdown.index, drawdown.values, 0.0, color="#a8432a", alpha=0.25)
    axes[1].plot(drawdown.index, drawdown.values, color="#a8432a", linewidth=1.2)
    axes[1].set_title(f"Portfolio Historical Drawdown (Max: {vm['max_drawdown']*100:.2f}%)")
    axes[1].set_ylabel("Drawdown (%)")
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(visuals_dir / "rolling_var_and_drawdown.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Daily Log Return Histogram with Normal vs Student-t Fit
    fig2, ax2 = plt.subplots(figsize=(9.5, 4.5), dpi=150)
    vals = port_r.to_numpy(dtype=float)
    x_grid = np.linspace(vals.min(), vals.max(), 400)
    mu_n, std_n = float(vals.mean()), float(vals.std(ddof=1))
    df_t, mu_t, scale_t = stats.t.fit(vals)

    ax2.hist(vals, bins=40, density=True, color="#d6d3cb", edgecolor="#ffffff", label="Portfolio Log Returns")
    ax2.plot(x_grid, stats.norm.pdf(x_grid, mu_n, std_n), color="#171715", linewidth=1.8, label="Normal Fit")
    ax2.plot(x_grid, stats.t.pdf(x_grid, df_t, mu_t, scale_t), color="#a8432a", linewidth=1.8, label=f"Student-t Fit (df={df_t:.2f})")
    ax2.axvline(-vm["historical_var_pct"], color="#a8432a", linestyle=":", linewidth=1.5, label=f"Hist. VaR (-{vm['historical_var_pct']*100:.2f}%)")
    ax2.set_title("Daily Portfolio Return Distribution vs Parametric Tail Fits")
    ax2.set_xlabel("Daily Log Return")
    ax2.set_ylabel("Density")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8)

    fig2.tight_layout()
    fig2.savefig(visuals_dir / "return_distribution_fit.png", bbox_inches="tight")
    plt.close(fig2)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run portfolio VaR, Expected Shortfall, and Kupiec/Christoffersen backtesting."
    )
    parser.add_argument("--tickers", nargs="+", default=["AAPL", "MSFT", "TSLA", "GOOGL"])
    parser.add_argument("--weights", nargs="+", type=float, default=None)
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", default="2025-06-30")
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--investment", type=float, default=100_000.0)
    parser.add_argument("--currency", default="USD", help="Notional currency code (default: USD)")
    parser.add_argument("--csv", default=None, help="Optional offline price CSV path")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--visuals-dir", default="visuals")
    args = parser.parse_args(argv)

    weights = args.weights or [1.0 / len(args.tickers)] * len(args.tickers)
    prices = load_prices(args.tickers, args.start, args.end, csv_path=args.csv)
    report = summarize_portfolio_report(
        prices, weights=weights, confidence=args.confidence, investment=args.investment
    )
    report["currency"] = args.currency

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "var_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame(report["component_var"]).to_csv(out_dir / "component_var.csv", index=False)

    if args.visuals_dir:
        export_visuals(
            prices, weights, report, Path(args.visuals_dir), confidence=args.confidence
        )

    vm = report["var_metrics"]
    cur = args.currency
    print(f"Portfolio ({', '.join(report['tickers'])}) | N={report['observations']} days | Notional={cur} {args.investment:,.0f}")
    print(f"Normal 95% VaR:     {vm['normal_var_pct']:.4%} ({cur} {vm['normal_var_amount']:,.2f})")
    print(f"Student-t 95% VaR:  {vm['student_t_var_pct']:.4%} ({cur} {vm['student_t_var_amount']:,.2f})")
    print(f"Historical 95% VaR: {vm['historical_var_pct']:.4%} ({cur} {vm['historical_var_amount']:,.2f})")
    print(f"Max Drawdown:       {vm['max_drawdown']:.2%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
