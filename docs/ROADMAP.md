# Roadmap

Dates are a plan, not a promise. Each release is small and tested.

| Release | Target | Scope |
|---|---|---|
| v0.1 | Dec 2026 (done) | Report engine: indicators, volatility, GARCH, tests, Monte Carlo, option scan on model prices, CLI |
| v0.2 | Dec 2026 (done) | Theme rotation: momentum ranking, trend filter, honest benchmark tests, first skill |
| v0.2.1 | Dec 2026 (done) | Corrections after the v0.2.0 audit; no new features |
| v0.3 | Jan 2027 | Option data: live Interactive Brokers chains with real bid/ask, IV and Greeks; daily storage in DuckDB and Parquet; implied-volatility surface; positions with portfolio Greeks; holding periods on the real exchange calendar (Y1: today a hold can pass a Monday or Tuesday expiry by one day) |
| v0.4 | Feb 2027 | Forecast and trades: HAR next to GARCH, walk-forward and Diebold-Mariano tests, implied vs forecast volatility, option backtest with real spreads, paper-trade journal, `option-check` skill |
| v0.5 | Mar 2027 | First, an event study that allows for volatility, before any use on news events (Y2: 6-11% false alarms instead of 5% when events fall on volatile days). News and macro: GDELT, Finnhub, FRED, sentiment scores (FinBERT, LLM), daily pre-market brief, stop alerts |
| v0.6 | Mar-Apr 2027 | Thesis study on LSEG Workspace data: do news features improve the volatility forecast? |
| v1.0 | May-Jun 2027 | Thesis/paper draft, documented results, polished package |

Option chains come first because old bid/ask quotes and implied volatilities are hard to get later:
every day not saved is lost. News archives can be downloaded afterwards.

## The question behind every release

Is this option cheap or dear? Compare the market's implied volatility with our own forecast.

- **Trading:** the answer decides whether to buy or sell a spread, always with a known maximum loss.
- **Thesis:** does news sentiment improve the forecast?
- **Rule:** no real money before the predicted odds have been checked against paper trades.

## Where each building block lives

| Block | Done | Planned |
|---|---|---|
| 1 Data | Daily prices (Yahoo, CSV) | IBKR chains v0.3; GDELT, Finnhub, FRED v0.5; LSEG v0.6 |
| 2 Storage | | DuckDB and Parquet v0.3 |
| 3 Models | GARCH, Monte Carlo, option scanner on model prices, theme rotation | IV surface and real prices v0.3; HAR v0.4; news sentiment v0.5 |
| 4 Validation | Theme backtest with costs and a random-pick test; size and power tests for the variance ratio and event study | Walk-forward, Diebold-Mariano and option backtest v0.4; news vs GARCH v0.6 |
| 5 Outputs | Report and rotation commands, first skill | Positions and Greeks v0.3; journal and `option-check` v0.4; daily brief and stop alerts v0.5 |
