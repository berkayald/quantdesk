# Changelog

## [0.1.0] - 2026-12-24

### Added
- `data`: load daily OHLCV from Yahoo Finance or CSV.
- `indicators`: RSI, z-score, %B, stochastic, MFI, Chaikin money flow, OBV, ATR, VWAP, volume profile.
- `volatility`: close-to-close, Parkinson and Garman-Klass estimators; GARCH(1,1)-t fit and forecasts.
- `stats`: Ljung-Box, Lo-MacKinlay variance ratio, bootstrap event study.
- `montecarlo`: GBM, stationary block bootstrap and GARCH-t simulators; distribution and touch probabilities.
- `options`: Black-Scholes prices, Greeks, implied volatility, strategies and hold-and-sell evaluation.
- `report` and `quantdesk report` command line.
- Tests and CI (ruff + pytest on Python 3.11 and 3.12).
