# Changelog

## [Unreleased]

### Added
- `storage`: option chains in Parquet files, read with DuckDB. `write_chain`, `read_chains` and `read_daily` (one
  chain per day, the closest to a given time). New dependencies: `duckdb` and `pyarrow`.
- `storage`: a price without its time is marked in `quote_issues`; `quote_delay` shows how old a delayed price is and
  `quote_time_basis` what its time means; readers can keep to chosen quote types and skip damaged files; theta and vega
  are stored in one fixed unit.
- `quantdesk capture`: records option chains from Interactive Brokers, read-only, with a plan (`--dry-run`), limits on
  the number of contracts, the price of the underlying for every row and a count of missing contracts. Only five kinds
  of messages can reach TWS, none about orders or positions. Setup and first run: `docs/IBKR.md`. Needs `ib_async` 2.1
  or newer (`pip install -e ".[ibkr]"`).
- `quantdesk capture` records the next four standard monthly expiries on a fixed grid of strikes (`--step`) and follows
  every contract it has recorded until its last trading day, however far the price moves. One trading class per expiry.
  `--max-contracts` limits the new contracts, `--max-total` all of them.
- `quantdesk capture` requests the price of an underlying up to three times, 20 seconds each, before it gives up, and
  then shows what TWS said. In the first run against a real TWS the price of SPY was missing in two of three runs.
- `quantdesk capture` says how many contracts have both bid and ask and how many have IV and Greeks. "48 of 48" only
  meant that TWS had answered, also with "no price". With the exchange open, fewer than 80% of the contracts near the
  money with both prices, or no IV and Greeks at all, give a warning and exit code 1. The stored data are unchanged.
- CI run on Windows.
- CI run on Python 3.10 with the oldest allowed version of every dependency.
- README notes on known limits of the bootstrap, the volatility cap and the rotation backtest.
- Independent expected values or general rules (sign, scale, parity, known limits) for the formulas that had no real
  test: indicators, volatility windows, Ljung-Box, simulation summaries, report rows, rotation comparison, data
  loading.
- `quantdesk forecast-test`: is our forecast of the 21-day volatility of the S&P 500 better than the VIX? Five fixed
  models (raw VIX, adjusted VIX, HAR, GARCH, HAR+VIX) in a walk-forward test with an embargo of 21 days, QLIKE,
  Diebold-Mariano for overlapping forecasts, and a second question on the Cboe iron condor index CNDR. The rule for the
  answer, the data rules and the false alarms and power of the test are in `docs/FORECAST_TEST.md`, written before the
  first run on real data.
- First result of the forecast test, unchanged: no evidence that HAR+VIX beats the adjusted VIX (gain 0.7% of the QLIKE,
  p = 0.80), and none that the gap predicts CNDR (p = 0.55). The first gate of the roadmap is not passed.
- `quantdesk price-action-test`: do three price rules (weekly close, sweep of the low, breakout) on 25 funds earn more
  than ordinary days of the same fund after costs? The signals of all funds are shifted together, Holm corrects for three
  rules, and 2000 to 2020 decides. A side question that passes no gate. Rules, funds, false alarms and power are in
  `docs/PRICE_ACTION_TEST.md`, written before the first run on real data.
- First result of the price action test, unchanged: no evidence of an advantage for any of the three rules. After costs all
  three fell behind ordinary days; before costs no difference is significant (Holm-corrected p from 0.42 to 0.71).

### Changed
- Roadmap: a sharper central question, capped-loss strategies for v0.4 and three gates before real money.
- Roadmap: the forecast test of v0.4 comes before the volatility surface and the exchange calendar of v0.3.

### Fixed
- `indicators.volume_profile`: a day without a price or volume gave an unreadable error or an empty profile. The
  error now names the day.
- `options.evaluate`: the default hold was 8 trading days but 14 calendar days, which charged three days of time
  decay too many: a fairly priced call lost 4.34 dollars on average instead of 0.46. Calendar days now follow from
  the trading days (8 become 11), as `report` already did.
- `report`: default strikes were rounded to whole dollars, so a 3 dollar stock got only two strikes and a 0.40 dollar
  stock crashed the program. The step is now at most 5% of the price.
- `quantdesk report`: `--hold 0` used the last simulated day, and `--expiry` without `--iv` silently left out the
  option section. Both are errors now, as are negative costs and a volatility of zero
  or above 5 (`--iv 51` instead of `0.51`).
- `indicators.volume_profile`: a highest price exactly on a bucket edge was counted in the bucket below.
- `report`: the Monte Carlo section now says that `touch` counts daily closes only.
- README and roadmap: CI does not run on every push, and releases are not tagged.

## [0.2.1] - 2026-12-24

Corrections after an independent audit of v0.2.0. Results from v0.2.0 that use the parts below are wrong
and should be run again.

### Fixed
- `stats.variance_ratio`: **every p-value was wrong.** The z statistic lacked the factor sqrt(n), so the test
  practically never rejected and reports suggested a random walk even for clearly predictable returns. With 500
  returns and an autocorrelation of 0.3 it gave p = 0.77 instead of 0.00000000002. The ratio itself was right.
- `stats.event_study`: p-values were too small when events come in clusters, because overlapping forward returns
  were treated as independent. On random walks with a 10-day horizon it raised a false alarm in 28% of cases
  instead of 5%. It now shifts the whole event pattern through time. The arguments `n_boot` and `seed` are gone.
- `report`: days to expiry were counted from today instead of from the last price. An old CSV gave a different
  result every day, and an expired option could appear as the best candidate (+961% in the audit). An expiry
  before the end of the holding period is now an error.
- `options.evaluate`: an option that expires during the hold was sold at a stock price from after its expiry.
  This is now an error.
- `options.evaluate`: the loss of short calls and ratio spreads was cut off at the wrong amount, and for a net
  credit a loss could be shown as a profit. The risk now comes from the payoff at expiry. It is infinite when
  more calls are sold than bought; `expected_return` is then `nan`.
- `options.evaluate`: the bid/ask cost ignored the number of contracts (5 contracts cost as much as 1), and
  commissions were missing altogether, so expected profits were too high.
- `quantdesk rotation`: a CSV sorted from newest to oldest was backtested backwards in time without a warning, which
  turned falling markets into gains. The command now sorts by date; `rotation.backtest` rejects unsorted or
  duplicate dates.

### Added
- `--commission` for `quantdesk report`, 0.65 dollars per contract and side by default.
- Size and power tests for the variance ratio and a false-alarm test for the event study.
- Tests with expected values from closed forms, hand calculations, textbook examples or numerical integration. The
  v0.2.0 tests were too weak: of 38 formulas broken on purpose they noticed 4. All 38 are noticed now.
- The look-ahead test for `rotation` changed all themes by the same factor and so could not see a leak in the
  ranking. It now changes each theme separately around every month end, and a new test checks the trading day.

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
