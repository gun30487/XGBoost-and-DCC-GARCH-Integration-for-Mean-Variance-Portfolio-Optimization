# To Boost or Not to Boost: XGBoost and DCC-GARCH Integration for Mean-Variance Portfolio Optimization

This repository contains the empirical framework and implementation code for a thesis study testing whether combining machine-learning return forecasts with econometric dynamic risk estimation improves on Markowitz's classical Mean-Variance portfolio framework.

## Project Overview

The core question: does replacing the historical inputs to Mean-Variance optimization with **XGBoost**-predicted expected returns and a **DCC-GARCH** (Dynamic Conditional Correlation GARCH) covariance forecast produce better risk-adjusted portfolios than a traditional historical-input baseline?

Three portfolio construction strategies are built monthly on a rolling out-of-sample basis (2021–2025, with a 3-year rolling training window) and compared head-to-head:

- **XGB+DCC** – expected returns from XGBoost, covariance from DCC-GARCH
- **HR+DCC** – historical average returns, covariance from DCC-GARCH
- **Benchmark (BM)** – historical average returns and historical covariance (the classical Markowitz baseline)

All three are optimized for maximum Sharpe ratio via `PyPortfolioOpt`'s efficient frontier, then evaluated on cumulative return, Sharpe ratio, Jensen's alpha, maximum drawdown, portfolio turnover, and sensitivity to transaction costs, with two-sample t-tests used to assess statistical significance of the differences.

![Cumulative return of the three strategies, 2021–2026, net of transaction costs](fig/Trading%20Strategy%20Returns%20Over%20Time%20With%20Transection%20Cost.png)
*Backtested cumulative returns of XGB+DCC, HR+DCC, and the historical Mean-Variance benchmark (BM), net of transaction costs.*

## Methodology

**Investment universe:** 10 country/regional equity and bond ETFs — `AGG`, `EWA`, `EWJ`, `EWU`, `EZU`, `INDA`, `IVV`, `MCHI`, `THD`, `VNM` — with daily price data pulled from Yahoo Finance (2018–2025).

**Return prediction (XGBoost):** For each asset and each monthly rebalance date, an `XGBRegressor` is trained on engineered features — multi-horizon log returns, GARCH conditional volatility, RSI, MACD, EMA deviations, ATR, ADX, plus asset-specific macroeconomic indicators (reduced via PCA) — to forecast next-period expected return. Hyperparameters are tuned with `Optuna` (TPE sampler, Hyperband pruning) using walk-forward time-series cross-validation.

**Covariance estimation (DCC-GARCH):** A DCC-GARCH model is fit on the asset return series each period to produce a forward-looking, time-varying covariance matrix, averaged over a 20-day forecast horizon.

**Portfolio optimization:** Predicted returns and covariance are fed into a mean-variance optimizer (max Sharpe, 2% risk-free rate, 0–30% per-asset weight bounds) to generate monthly target weights, which are then backtested with and without transaction costs (including a breakeven transaction-cost analysis).

## Repository Structure

* `MVP_Optimization_XGB+DCC.ipynb` – Master notebook: data pipeline, XGBoost/DCC-GARCH model coupling, monthly rebalancing optimization, and backtest evaluation.
* `MACRO_DATA/` – Per-ETF macroeconomic indicator series used as XGBoost features.
* `XGB_model/` – Saved (cached) XGBoost models, one per asset per rebalance month.
* `DCC_model/` – Saved (cached) DCC-GARCH models, one per rebalance month.
* `fig/` – Exported plots: efficient frontiers per period, XGBoost return predictions, cumulative return comparisons, portfolio allocation weights over time, drawdowns, rebalancing intensity, and Sharpe ratio sensitivity to transaction costs.
* `Portfolio_data.xlsx`, `Portfolio_ETF_data.xlsx`, `Portfolio_ETF_data_EDITED.xlsx` – Structured price/return datasets used as model inputs.
* `Portfolio_sharp.xlsx`, `Portfolio_sharp_no_tr.xlsx`, `Portfolio_sharpe_no_tr.xlsx` – Backtest performance outputs (with and without transaction costs).

## Key Libraries

`xgboost`, `optuna`, `arch`, `mgarch`, `pypfopt` (PyPortfolioOpt), `scikit-learn`, `statsmodels`, `ta`, `yfinance`, `pandas`, `numpy`.
