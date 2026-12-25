# quantdesk

[![CI](https://github.com/berkayald/quantdesk/actions/workflows/ci.yml/badge.svg)](https://github.com/berkayald/quantdesk/actions/workflows/ci.yml)

A personal quant research desk in Python. One command turns daily prices into a research report:
technical and order-flow indicators, volatility estimators, a GARCH(1,1)-t model, tests for
predictability, Monte Carlo price paths and a scan of option strategies held for a few days.

```bash
quantdesk report NASA --expiry 2027-03-19 --iv 0.51
```

It grew out of real trade analyses (MagnaChip, Nvidia, a space-sector ETF) and is being extended
step by step into a research tool and an MSc thesis on whether news sentiment improves volatility
forecasts. See the [roadmap](docs/ROADMAP.md).

**First result:** in a walk-forward test on the S&P 500 from 2000 to 2026 there was
[no evidence](docs/results/forecast-test-1.md) that our 21-day volatility forecast beats the VIX (p = 0.80), nor that
the gap between the two predicts the return of an iron condor index.

**Second result:** three simple price rules on 25 funds showed [no evidence](docs/results/price-action-test-1.md) of an
advantage over ordinary days from 2000 to 2020. After costs of 0.20% all three fell behind them: by 0.13% per week
held (weekly close), 0.13% per trade (sweep of the low) and 0.32% per trade (breakout).

> Research and education only. Model prices are not market quotes and nothing here is investment advice.

## What it does

| Module | Contents | Concepts |
|---|---|---|
| `data` | Daily OHLCV from Yahoo Finance or any CSV | One clean data shape for everything else |
| `indicators` | RSI, z-score, %B, stochastic, MFI, Chaikin money flow, OBV, ATR, VWAP, volume profile | Overbought/oversold, buyer vs seller pressure, where holders' cost basis sits |
| `volatility` | Close-to-close, Parkinson, Garman-Klass, GARCH(1,1) with Student-t errors | Volatility clustering, fat tails, persistence |
| `stats` | Ljung-Box, Lo-MacKinlay variance ratio, event study with a circular-shift test | Is there any predictability, or is it a random walk? |
| `montecarlo` | GBM, stationary block bootstrap, GARCH-t paths; touch probabilities | Risk and dispersion, not direction (paths are martingales by default) |
| `options` | Black-Scholes prices and Greeks, implied volatility, strategies, hold-and-sell evaluation | Put-call parity, theta/vega trade-offs, spreads vs single calls |
| `rotation` | Monthly theme rotation: momentum ranking, trend filter, costs, random-pick test | Does following the money beat simply holding the market? |
| `storage` | Option chains with bid, ask, implied volatility and Greeks in Parquet files, read with DuckDB | Point-in-time data: what was known when, and how good the quote was |
| `ibkr` | Records option chains from Interactive Brokers, read-only | Bid, ask and delay of real quotes |
| `forecast` / `evaluation` | Walk-forward forecasts of the 21-day variance (VIX, HAR, GARCH), QLIKE, Diebold-Mariano, CNDR | Do we forecast better than the market? [Rules fixed in advance](docs/FORECAST_TEST.md) |
| `price_action` | Three price rules on 25 funds: excess return over ordinary days, costs, joint shift test, Holm | Do simple chart rules work after costs? [Rules fixed in advance](docs/PRICE_ACTION_TEST.md) |
| `report` / `cli` | Markdown report and command line | Reproducible research |

## Install

Python 3.10 or newer.

```bash
git clone https://github.com/berkayald/quantdesk.git
cd quantdesk
python -m venv .venv
.venv\Scripts\activate        # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -e ".[data,dev]"
```

## Use

```bash
# download two years from Yahoo Finance and print the report
quantdesk report NVDA

# add an option scan: expiry and at-the-money implied volatility
quantdesk report NASA --expiry 2027-03-19 --iv 0.51 --hold 8 --out reports/nasa.md

# work offline from your own CSV (columns: date, open, high, low, close, volume)
quantdesk report MX --csv data/mx.csv

# rank themes by momentum and backtest the rotation rule
quantdesk rotation --csv themes.csv --benchmark SPY --top 2

# is our volatility forecast better than the VIX? (downloads daily data into the folder)
quantdesk forecast-test --data ~/quant-data

# do three simple price rules earn more than ordinary days, after costs?
quantdesk price-action-test --data ~/quant-data
```

From Python:

```python
from quantdesk import data, options, report

df = data.load_prices("NASA")
rep = report.build_report(df, "NASA")
print(rep.to_markdown())

spread = options.bull_call_spread(20, 25)
print(spread.greeks(S=21.14, T=87 / 365, r=0.0375, sigma=0.51))
```

Option chains are stored outside the repository, in a folder you choose:

```python
from datetime import datetime, time, timezone
from quantdesk import storage

# or set QUANTDESK_DATA_DIR once and leave out root; a folder inside a git repository is refused
storage.write_chain(quotes, underlying="SPX", captured_at=datetime.now(timezone.utc), source="ibkr",
                    exchange_tz="America/New_York", contracts_requested=500, theta_unit="calendar_day",
                    vega_unit="point", units_verified=False, root="D:/market-data")
storage.read_daily("SPX", at=time(15, 45), root="D:/market-data")  # the chain closest to 15:45 New York time
```

`quotes` is a DataFrame with one row per contract; `storage.SCHEMA` lists the fields.

Record chains from a running TWS or IB Gateway (read-only; see [docs/IBKR.md](docs/IBKR.md) for the setup):

```bash
pip install -e ".[ibkr]"
quantdesk capture SPY SPX:IND:CBOE --dry-run   # expiries, contracts and time
quantdesk capture SPY SPX:IND:CBOE
```

## Skills

[`skills/`](skills) holds instructions that let an AI assistant run these analyses the same way every
time. The first one is [theme-rotation](skills/theme-rotation/SKILL.md).

## Method notes

- **Monte Carlo without drift.** Each simulator removes the mean so that the expected price stays
  at today's level. The median still drifts down when volatility is high (volatility drag); that is
  arithmetic, not a forecast. `touch` probabilities count daily closes only, so they are too low for orders that
  trigger within the day: for a level 10% away, 40% volatility and 63 days, 55% instead of 60%.
- **Bootstrap.** Historical daily returns are resampled in blocks of random length (mean 10 days),
  which keeps fat tails and volatility clustering that a normal distribution misses.
  The mean is corrected day by day, which leaves the autocorrelation inside a block. The paths are therefore only
  approximately martingales: at an autocorrelation of 0.1 or less the average price after 63 days was about 0.2%
  off, but at 0.3 it was 7% too high.
- **GARCH-t.** Near-integrated fits (persistence close to 1) can explode, so conditional volatility
  is capped at 200% a year in simulation. The cap applies from the second day; the first day uses the fitted
  variance as it is, so it can be higher after an extreme move. Treat it as the stress case.
- **Options.** Strategies are bought at model mid plus half the bid/ask spread per leg, marked to
  model after the holding period and sold at mid minus half the spread. A flat implied volatility is
  assumed unless you change it; real quotes include skew. The default half spread is 5 cents, which is
  far too low for thinly traded options: pass `--half-spread` from a real quote.
  Commissions default to 0.65 dollars per contract and side (Interactive Brokers' US rate for small volumes and
  premiums from 10 cents, checked in December 2026); change them with `--commission`. The minimum of 1 dollar per
  order and exchange and regulatory fees are not included. Days to expiry are counted from the last price in the data.
- **Rotation.** Weights are reset to their target every day without a charge, while real holdings drift between
  rebalances. In 20 synthetic markets this understated turnover by about 4%; the yearly return differed by 0.1
  percentage points on average and 0.8 at most.
- **Event study.** Neighbouring days share most of their forward return, so ten events in a row are not ten
  independent observations. The p-value compares the events with the same pattern moved to every other date.

- **Stored chains.** Every chain is one file that never changes. Each quote says whether it was live, frozen, delayed
  or delayed and frozen, and which option price its implied volatility comes from. Missing values stay missing. Bad
  quotes (bid above ask, a negative price, a zero ask, a price without its time) are kept and named in
  `quote_issues`, so filter on it. `quote_delay` says how far a price was behind the market, and
  `quote_types=["live"]` reads live quotes only. Theta is per share and calendar day, vega per share and volatility
  point; `greek_units` says whether the units of the source were checked.
  `session_date` is the date at the exchange when the chain was captured; a frozen quote can be older, as
  `quote_delay` says. A chain is complete if `contracts_received` plus `contracts_unlisted` (the source knows no such
  contract) equals `contracts_requested`. `quote_time_basis` says whether a time is that of the exchange or of the
  arrival; Interactive Brokers gives no time for bid and ask. Compare `quote_time` with `underlying_quote_time` before using an implied volatility.

## Development

```bash
ruff check .
pytest -q
```

Continuous integration runs both on every pull request and on every push to `main`. A second job runs the tests on
Python 3.10 with the oldest allowed version of every dependency, a third one on Windows. Contributions follow one
issue, one branch, one pull request; see [docs/LEARNING.md](docs/LEARNING.md) for the issues planned for the next
releases.

## License

MIT
