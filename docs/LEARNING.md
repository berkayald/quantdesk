# Learning path and open issues

Each item below is meant to become one GitHub issue, solved on its own branch and merged with a pull
request. Each teaches one concept and leaves a visible result in the repo.

## Good first issues

1. **Plot the report** (any time). Add `quantdesk plot TICKER` that saves price + SMAs + RSI and the Monte Carlo
   fan chart as PNG (matplotlib). *Learn:* visual checks of model output.
2. **HAR-RV model** (v0.4; done for 21 days in `forecast`). Add `volatility.fit_har` (Corsi, 2009): daily, weekly and monthly realized
   variance as regressors. *Learn:* the main benchmark for volatility forecasting in the thesis.
3. **Put strategies** (v0.4). Add `long_put`, `bear_put_spread` and `bull_put_spread` (credit) to `options`,
   with tests based on put-call parity. *Learn:* Tutorial 5 of Pricing in Derivative Markets.
4. **Volatility skew input** (v0.3). Let `evaluate` take an IV per strike instead of one flat IV.
   *Learn:* volatility smiles and why Black-Scholes needs them.
5. **Merton jump-diffusion simulator** (v0.5). Add `montecarlo.merton` and compare it with the bootstrap.
   *Learn:* jump risk, and the bridge to news-driven jumps in the thesis.
6. **Walk-forward evaluation** (v0.4; done for 21 days in `forecast`, one day ahead is open). Add a function that refits GARCH on an expanding window and scores
   one-day-ahead forecasts with QLIKE and MSE. *Learn:* out-of-sample testing done right.

## For v0.3 (Interactive Brokers)

- Connect with `ib_async` to TWS or IB Gateway in a paper account.
- Pull an option chain with bid, ask, IV and Greeks; replace model prices in the option scan.
- Read current positions and show portfolio delta, theta and vega.
