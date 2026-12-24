# Changelog

## [0.2.0] - 2026-12-24

### Added
- `rotation`: monthly theme rotation with momentum ranking, trend filter, costs and a random-pick test.
- `quantdesk rotation` command and `--half-spread` option for `quantdesk report`.
- `skills/theme-rotation`: the workflow as an assistant skill.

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
