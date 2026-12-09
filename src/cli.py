from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yfinance as yf
from pandas_datareader import data as pdr

from src.portfolio_risk import summarize_portfolio_report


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
    parser.add_argument("--csv", default=None, help="Optional offline price CSV path")
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args(argv)

    weights = args.weights or [1.0 / len(args.tickers)] * len(args.tickers)
    prices = load_prices(args.tickers, args.start, args.end, csv_path=args.csv)
    report = summarize_portfolio_report(
        prices, weights=weights, confidence=args.confidence, investment=args.investment
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "var_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame(report["component_var"]).to_csv(out_dir / "component_var.csv", index=False)

    vm = report["var_metrics"]
    print(f"Portfolio ({', '.join(report['tickers'])}) | N={report['observations']} days")
    print(f"Normal 95% VaR:     {vm['normal_var_pct']:.4%} (INR {vm['normal_var_amount']:,.2f})")
    print(f"Student-t 95% VaR:  {vm['student_t_var_pct']:.4%} (INR {vm['student_t_var_amount']:,.2f})")
    print(f"Historical 95% VaR: {vm['historical_var_pct']:.4%} (INR {vm['historical_var_amount']:,.2f})")
    print(f"Max Drawdown:       {vm['max_drawdown']:.2%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
