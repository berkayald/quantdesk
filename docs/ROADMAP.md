# Roadmap

Dates are a plan, not a promise. Each release is small and tested.

| Release | Target | Scope |
|---|---|---|
| v0.1 | Dec 2026 (done) | Report engine: indicators, volatility, GARCH, tests, Monte Carlo, option scan on model prices, CLI |
| v0.2 | Dec 2026 (done) | Theme rotation: momentum ranking, trend filter, honest benchmark tests, first skill |
| v0.2.1 | Dec 2026 (done) | Corrections after the v0.2.0 audit; no new features |
| v0.3 | Jan 2027 | Option data: live Interactive Brokers chains with real bid/ask, IV and Greeks; daily storage in DuckDB and Parquet; implied-volatility surface; positions with portfolio Greeks; holding periods on the real exchange calendar (Y1: today a hold can pass a Monday or Tuesday expiry by one day) |
| v0.4 | Feb 2027 | Forecast and trades: HAR next to GARCH, walk-forward and Diebold-Mariano tests, implied vs forecast volatility, option backtest with real spreads on strategies with a capped loss and little dependence on direction (iron condors; a call plus a put on low-priced stocks), first on S&P 500 index options; paper-trade journal, `option-check` skill |
| v0.5 | Mar 2027 | First, an event study that allows for volatility, before any use on news events (Y2: 6-11% false alarms instead of 5% when events fall on volatile days). News and macro: GDELT, Finnhub, FRED, sentiment scores (FinBERT, LLM), daily pre-market brief, stop alerts |
| v0.6 | Mar-Apr 2027 | Thesis study on LSEG Workspace data: do news features improve the volatility forecast? |
| v1.0 | May-Jun 2027 | Thesis/paper draft, documented results, polished package |

The forecast test of v0.4 was moved ahead of the rest of v0.3 (surface, exchange calendar, positions) in December 2026,
because it is the first of the three gates below. Its rules are in [FORECAST_TEST.md](FORECAST_TEST.md).

v0.4 also has a side question: do three simple price rules on 25 funds earn more than ordinary days after costs? The rules
forecast direction, which the main plan avoids, so a "yes" passes none of the gates below. They were fixed in advance in
[PRICE_ACTION_TEST.md](PRICE_ACTION_TEST.md). First result (December 2026):
[no evidence for any of the three](results/price-action-test-1.md).

Option chains come first because old bid/ask quotes and implied volatilities are hard to get later:
every day not saved is lost. News archives can be downloaded afterwards.

## The question behind every release

**Does the gap between implied and forecast volatility predict what a capped-loss strategy within our budget earns
after costs?** If the data shows no such link, that is the result and it is reported as such.

- **Trading:** the answer decides whether to buy or sell volatility, always with a known maximum loss that fits
  the budget.
- **Thesis:** does news sentiment improve the forecast?

Three gates before any real money, in this order:

1. The forecast is better than the market's own on data it has not seen. **Not passed** (December 2026, first attempt):
   [no evidence that HAR+VIX beats the adjusted VIX](results/forecast-test-1.md), p = 0.80.
2. The trading rule earns money on data it has not seen, after real costs (recorded bid and ask, commissions).
3. Paper trades confirm the probabilities the model predicts.

## Where each building block lives

| Block | Done | Planned |
|---|---|---|
| 1 Data | Daily prices (Yahoo, CSV); option chains from IBKR; VIX and CNDR history from Cboe; daily prices of 25 funds for the price action test | GDELT, Finnhub, FRED v0.5; LSEG v0.6 |
| 2 Storage | Option chains in Parquet, read with DuckDB; recording with `quantdesk capture`, each contract until it expires | |
| 3 Models | GARCH, HAR with and without the VIX, Monte Carlo, option scanner on model prices, theme rotation | IV surface and real prices v0.3; news sentiment v0.5 |
| 4 Validation | Theme backtest with costs and a random-pick test; size and power tests for the variance ratio and event study; walk-forward forecast test with Diebold-Mariano (`quantdesk forecast-test`), [first result: no](results/forecast-test-1.md); shift test for price rules on many funds with costs (`quantdesk price-action-test`), [first result: no](results/price-action-test-1.md) | Option backtest v0.4; news vs GARCH v0.6 |
| 5 Outputs | Report, rotation, capture, forecast-test and price-action-test commands, first skill | Positions and Greeks v0.3; journal and `option-check` v0.4; daily brief and stop alerts v0.5 |
