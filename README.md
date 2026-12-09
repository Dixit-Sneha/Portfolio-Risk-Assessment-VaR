# Portfolio Risk Assessment & 1-Day 95% Value at Risk (VaR)

A Python quantitative finance project measuring daily downside risk for an equal-weighted 4-stock US equity portfolio (`AAPL`, `MSFT`, `TSLA`, `GOOGL`) over `2020-01-01` to `2025-06-30` (`1,378` daily return observations) using parametric and non-parametric Value at Risk (VaR), Expected Shortfall (CVaR), drawdown analysis, and historical backtesting.

## Key Features

- **Market Data Retrieval (`yfinance` with `stooq` fallback)**: Fetches split- and dividend-adjusted daily closing prices and computes portfolio daily log returns.
- **Distribution & Normality Diagnostics**: Compares Normal and Student's t fits via `scipy.stats`, runs a one-sample t-test on mean daily return, and tests normality using Jarque-Bera.
- **1-Day 95% VaR & Expected Shortfall (CVaR)**: Computes parametric Normal VaR, Student's t VaR, Historical Simulation VaR, and corresponding 95% Expected Shortfall on a ₹100,000 notional portfolio.
- **Diversification & Drawdown Analytics**: Quantifies portfolio volatility reduction vs. weighted individual volatilities and computes maximum drawdown and recovery duration.
- **Backtesting & Rolling Risk**: Evaluates static VaR exception rates in return-space alongside a 60-day rolling historical VaR trajectory.

## Verified Results (`2020-01-01` to `2025-06-30`, `1,378` Trading Days)

| Metric | Value |
| --- | --- |
| Portfolio Tickers (Equal Weights 25% each) | `AAPL`, `MSFT`, `TSLA`, `GOOGL` |
| Highest Individual Daily Variance | `TSLA` (`0.001831`) |
| Weighted Average Volatility vs. Portfolio Volatility | `0.0258` vs. `0.0211` (diversification benefit `0.0046`) |
| Jarque-Bera Normality Test | `JB = 1513.63`, `p < 0.0001` (fat-tailed non-normal returns) |
| One-Sample t-Test (`H0: mean = 0`) | `t = 1.778`, `p = 0.0756` |
| 1-Day 95% VaR (Normal) | `3.3767%` (INR `3,376.74`) |
| 1-Day 95% VaR (Student's t, `df = 4.21`) | `3.0839%` (INR `3,083.85`) |
| 1-Day 95% VaR (Historical Simulation) | `3.3851%` (INR `3,385.15`) |
| 1-Day 95% Expected Shortfall (Normal vs. Historical) | `4.2603%` vs. `4.9529%` |
| Maximum Drawdown | `-47.50%` (`2022-01-03` to `2023-01-05`) |
| Recovery Date & Duration | `2024-06-26` (`905` calendar days) |
| VaR Backtest Exceptions (Normal / Historical) | `69 / 1,378` days (`5.01%`, expected `~5.00%`) |

## Tech Stack

- **Python 3.12+**
- **Pandas & NumPy** for log-return transformation, correlation, and rolling risk windows
- **SciPy (`stats`)** for Normal/Student-t fitting, Jarque-Bera, and t-tests
- **yfinance & pandas-datareader** for historical OHLCV market data
- **Matplotlib & Seaborn** for distribution, correlation, drawdown, and rolling VaR plots
- **Pytest & Ruff** for automated verification

## Project Structure

```text
Portfolio-Risk-Assessment-1-Day-95_-VaR-Calculation/
├── .github/workflows/ci.yml      # Ruff lint and pytest CI
├── src/portfolio_risk.py         # Tested log-return, VaR, ES, and drawdown functions
├── tests/test_portfolio_risk.py  # Unit tests for VaR calculations and validation
├── Sneha_Dixit_var.ipynb         # Reproducible analysis and visualization notebook
├── requirements.txt
└── README.md
```

## Setup & Verification

```bash
python -m venv .venv
# Activate virtual environment, then:
pip install -r requirements.txt pytest ruff
ruff check src/ tests/
pytest tests/ -v
```

To run the notebook:

```bash
jupyter notebook Sneha_Dixit_var.ipynb
```
