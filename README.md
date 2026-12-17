# Portfolio Risk Assessment & 1-Day 95% Value at Risk (VaR)

An installable Python quantitative risk engine and analysis suite measuring daily downside risk for an equal-weighted 4-stock US equity portfolio (`AAPL`, `MSFT`, `TSLA`, `GOOGL`) over `2020-01-01` to `2025-06-30` (`1,378` daily return observations).

## Key Capabilities

- **Multi-Method 1-Day 95% VaR & Expected Shortfall (CVaR)**: Computes Parametric Normal VaR, Student's t VaR (`scipy.stats.t`), Historical Simulation VaR, and Normal/Historical Expected Shortfall.
- **Formal Regulatory Backtesting**: Implements **Kupiec Proportion of Failures (POF)** likelihood-ratio coverage tests and **Christoffersen Markov Independence** clustering tests (`src/portfolio_risk.py`).
- **Component Risk Decomposition & Performance Ratios**: Decomposes portfolio variance into per-asset Marginal/Component VaR contributions alongside annualized Sharpe and Sortino ratios.
- **Reproducible CLI Pipeline (`portfolio-var`)**: Exports structured JSON (`var_report.json`) and CSV (`component_var.csv`) risk reports from live `yfinance`/`stooq` feeds or offline CSV files.

## Verified Results (`2020-01-01` to `2025-06-30`, `1,378` Trading Days)

| Metric | Value |
| --- | --- |
| Portfolio Tickers (Equal Weights 25% each) | `AAPL`, `MSFT`, `TSLA`, `GOOGL` |
| Highest Individual Daily Variance | `TSLA` (`0.001831`) |
| Weighted Average Volatility vs. Portfolio Volatility | `0.0258` vs. `0.0211` (diversification benefit `0.0046`) |
| Jarque-Bera Normality Test | `JB = 1513.63`, `p < 0.0001` (fat-tailed non-normal returns) |
| One-Sample t-Test (`H0: mean = 0`) | `t = 1.778`, `p = 0.0756` |
| 1-Day 95% VaR (Normal) | `3.3767%` (USD `3,376.74` per USD 100,000 notional) |
| 1-Day 95% VaR (Student's t, `df = 4.21`) | `3.0839%` (USD `3,083.85` per USD 100,000 notional) |
| 1-Day 95% VaR (Historical Simulation) | `3.3851%` (USD `3,385.14` per USD 100,000 notional) |
| 1-Day 95% Expected Shortfall (Normal vs. Historical) | `4.2603%` vs. `4.9529%` |
| Maximum Drawdown | `-47.50%` (`2022-01-03` to `2023-01-05`) |
| Recovery Date & Duration | `2024-06-26` (`905` calendar days) |
| VaR Backtest Exceptions (Normal / Historical) | `69 / 1,378` days (`5.01%`, expected `~5.00%`) |

## Project Structure

```text
Portfolio-Risk-Assessment-VaR/
├── .github/workflows/ci.yml      # Ruff lint and pytest CI
├── src/
│   ├── portfolio_risk.py         # VaR, ES, Kupiec POF, Christoffersen, Component VaR, Sharpe/Sortino
│   └── cli.py                    # CLI pipeline outputting JSON/CSV reports and visuals (--currency, --visuals-dir)
├── tests/test_portfolio_risk.py  # Unit and CLI integration tests
├── visuals/                      # Generated rolling VaR/drawdown and return distribution plots
├── Sneha_Dixit_var.ipynb         # Interactive exploratory notebook
├── pyproject.toml                # Installable package & tool config
├── requirements.txt
```

## Installation & Usage

```bash
python -m venv .venv
# Activate virtual environment, then:
pip install -e . pytest ruff

# Run CLI risk report
python -m src.cli --tickers AAPL MSFT TSLA GOOGL --start 2020-01-01 --end 2025-06-30 --currency USD --output-dir outputs --visuals-dir visuals

# Verify code quality and tests
ruff check src/ tests/
python -m pytest tests/ -v
```

## Visuals

![Rolling 95% VaR and Portfolio Drawdown](visuals/rolling_var_and_drawdown.png)

![Daily Return Distribution and Tail Risk Fit](visuals/return_distribution_fit.png)
