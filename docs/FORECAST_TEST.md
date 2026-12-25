# Forecast test: do we beat the VIX?

Can past prices improve on what the VIX already says about the volatility of the S&P 500 over the next 21 trading
days? This page fixes the models, the measures and the rule for the answer. It was written before the code was run on
real data. Later changes are marked as "after seeing the result", with the number of the attempt.

Result of attempt 1, code 0ba4f08: **no** ([report](results/forecast-test-1.md)).

```bash
pip install -e ".[data]"
quantdesk forecast-test --data "C:\quant-data" --out report.md
```

The files are downloaded once into the data folder, outside the repository, and read from there afterwards. The report
holds summary numbers only, the dates and checksums of the files and the commit of the code. The first result goes into
the repository in its own pull request, also when it is negative.

## The rule for the answer

One comparison decides: **HAR+VIX against the adjusted VIX.** Beating the raw VIX is not enough, because the VIX is
usually above the volatility that follows and removing that gap is not forecasting skill.

- **Yes:** over all days since 2000 the mean QLIKE of HAR+VIX is lower, the two-sided Diebold-Mariano p-value is below
  0.05, and the t statistic is above the critical value of 1.9603 (see "Testing the test").
- **Fragile yes:** the same, but HAR+VIX is no longer better without 2008 and 2020.
- **No:** anything else. The report then says that there is no evidence.

HAR and GARCH are also compared with the adjusted VIX, with Holm's correction. These side results do not change the
answer.

## What was known beforehand

This is not a test on untouched data. On 2026-12-24 a pre-test was run on five years of SPY and VIX prices from
Interactive Brokers, with 733 test days from 2023-12-21 to 2026-11-23:

| Forecast | QLIKE |
|---|---|
| Adjusted VIX | 0.328 |
| HAR+VIX | 0.333 |
| Raw VIX | 0.337 |
| HAR | 0.351 |
| Volatility of the last 21 days | 0.546 |

HAR+VIX and the adjusted VIX did not differ significantly (p = 0.43), and the gap between HAR and the VIX did not
predict CNDR (p = 0.29). The report therefore shows that period and the time before it in separate rows; the row before
it holds only forecasts whose 21 days were over by 2023-12-20. The rule for the answer stays the same and uses the
whole period. How 2008 and 2020 went is common knowledge too, so the choice of models cannot be fully independent of it.

## Data

| Series | Source | Used for |
|---|---|---|
| VIX close, from 1990 | Cboe `VIX_History.csv` | The market's forecast |
| S&P 500 (`^GSPC`) high, low, close, from 1990 | Yahoo Finance | Outcome, HAR, GARCH |
| CNDR | Cboe `CNDR_History.csv` | Second question |
| 13-week Treasury bill rate (`^IRX`) | Yahoo Finance | Interest in the CNDR return |
| S&P 500 (`^spx`) | Stooq | Check only |

Opening prices are not used. Values of the current day in New York are dropped before a file is saved, because the day
may not be over.

**Closing times differ.** The S&P 500 closes at 16:00 New York time and the VIX at 16:15, so models with the VIX may
know 15 minutes more. A side check repeats the main comparison with the VIX of the day before in both models. It does
not change the answer.

**Rules for bad data.** The calendar is the days with a valid S&P 500 close. Nothing is filled from the future, and the
report counts the days each rule applied to.

| Case | What happens |
|---|---|
| High equal to low, missing, or a close outside the range | The range of that day counts as missing. The 5-day average needs 4 valid days, the 21-day average 15. The daily value is the last valid one, at most 5 days old. |
| S&P 500 close missing on a day with a VIX | Not filled. The next return covers both days; the day is listed. |
| VIX missing | No forecast and no training row for any model on that day. |
| Variance of the next 21 days is zero | The day is left out for all models, because the logarithm and QLIKE do not exist. |
| CNDR missing on the first or last day of a holding period | Left out of the second question only. |
| Interest rate missing | The last value, at most 5 days old; otherwise left out of the second question. |
| The same date twice | Used once if the values agree, otherwise the program stops. |
| Stooq not available | The test goes on and the report says "could not be checked with a second source". |

Days on which the daily return of Yahoo and Stooq differs by more than 0.1 points are listed, never corrected.

## Outcome and models

The outcome on day t is the annualized variance of the next 21 daily log returns with a mean of zero:
`252 / 21 * (r[t+1]^2 + ... + r[t+21]^2)`. Every model uses only what is known at the close of day t.

| Model | Forecast |
|---|---|
| Raw VIX | `(VIX / 100)^2` |
| Adjusted VIX | Regression of the log outcome on `ln VIX^2` |
| HAR | Regression of the log outcome on the logs of the mean Parkinson variance of the last 1, 5 and 21 days |
| GARCH | GARCH(1,1) with Student-t errors, mean variance over 21 days |
| HAR+VIX | The three HAR terms and `ln VIX^2` |

Logs keep forecasts positive. The way back from logs is corrected with the average exponential of the training errors
(Duan, 1983). No other variable, window or model is tried.

**Walk-forward.** Training starts in 1990 and grows. The first forecast is on the first trading day of 2000. Models are
fitted again every 21 days and forecast every day. A fit on day t uses outcomes of day t-21 at the latest, because only
those are complete. A test replaces all later data by nonsense and checks that no earlier forecast changes.

## Measures

- **QLIKE:** `x - ln(x) - 1` with `x = outcome / forecast`. It ranks forecasts correctly even when the outcome is a noisy
  measure of the variance (Patton, 2011). The mean squared error is shown for information.
- **Diebold-Mariano:** the outcomes of neighbouring days share up to 20 of 21 returns, so the standard error is
  Newey-West with 42 lags, with the small-sample factor of Harvey, Leybourne and Newbold (1997).
- **21 separate series** with one forecast every 21 days have no overlap. The report says in how many HAR+VIX is better.
- **2008 and 2020** have their own rows, without p-values: a year has only 12 periods without overlap.

## Testing the test

HAR+VIX contains the adjusted VIX model. For such nested models the Diebold-Mariano statistic need not follow the usual
distribution. `python -m quantdesk.forecast_sim` therefore runs these two models, with the same growing window, on
invented histories as long as the real one (9,310 days). The assumptions were chosen before the real data was used: the
log variance is an AR(1) with a standard deviation of 0.9, and daily returns have fat tails (6 degrees of freedom).

**False alarms.** Here only the VIX carries information: it is the exact expected variance, 2,000 histories per row.

| Persistence of the variance | False yes at the usual limit | 97.5% point of t | Mean gain | QLIKE of the adjusted VIX |
|---|---|---|---|---|
| 0.97 | 0.05% | 0.91 | -0.00070 | 0.226 |
| 0.98 | 0.05% | 0.94 | -0.00058 | 0.194 |
| 0.99 | 0.05% | 0.91 | -0.00046 | 0.151 |

**The critical value** is the largest of the usual two-sided 5% limit and the three simulated 97.5% points. The
simulation can only make the test stricter, never easier. All three points are below the usual limit, so it stays at
**1.9603**.

**Power.** Here the VIX also contains slow noise, so past prices really help. 500 histories per row.

The gain is in percent of the QLIKE of the adjusted VIX; the columns are the persistence of the variance.

| Noise in `ln VIX^2` | Gain, yes at 0.97 | Gain, yes at 0.98 | Gain, yes at 0.99 |
|---|---|---|---|
| 0.05 | -0.32%, 0.2% | -0.27%, 0.0% | -0.29%, 0.0% |
| 0.1 | -0.17%, 0.8% | -0.07%, 0.6% | -0.10%, 1.2% |
| 0.15 | 0.31%, 6.4% | 0.42%, 6.8% | 0.69%, 9.8% |
| 0.2 | 1.33%, 22.0% | 1.60%, 27.2% | 2.20%, 35.2% |
| 0.25 | 2.96%, 50.2% | 3.44%, 53.2% | 5.04%, 67.0% |
| 0.3 | 4.93%, 71.8% | 5.76%, 77.0% | 7.83%, 82.2% |
| 0.4 | 9.24%, 89.8% | 11.44%, 93.8% | 15.17%, 97.8% |
| 0.5 | 14.06%, 97.4% | 16.85%, 97.8% | 22.09%, 99.0% |

An improvement of about **7% of the QLIKE of the adjusted VIX** (6.8% to 7.4%, or 0.014 to 0.019) is found with a
probability of 80%. An improvement of 3% is found about half of the time.

The test is therefore strict: without a real advantage it almost never says yes, but it needs a clear advantage to do
so. The three extra coefficients cost accuracy, which is the point: the question is whether HAR+VIX forecasts better in
practice, not whether its coefficients differ from zero. The simulated QLIKE of the adjusted VIX is lower than the 0.328
of the pre-test. Real volatility is harder to forecast than the invented one, so the real test may be weaker than this.

Added after the first result: with the standard error of the real run, an improvement of about 8% would be found with a
probability of 80%.

## Second question: does the gap predict CNDR?

CNDR sells S&P 500 options with a delta of about 0.20 every month and buys those of about 0.05: an iron condor, whose
loss is limited.

- **Signal:** `ln(VIX^2) - ln(HAR+VIX forecast)` at the close of day t, whatever the answer to the first question.
- **Outcome:** the CNDR return from the close of t+1 to the close of t+22, less interest.
- **Test:** regression of the outcome on the signal, Newey-West with 42 lags. Yes needs a positive slope and p < 0.05:
  whoever sells dear options should earn more. With an unrelated signal (persistence 0.97 to 0.99, 2,000 histories each)
  p is below 0.05 in 7.0% to 8.2% and the false yes comes in 3.9% to 4.1% instead of 2.5%, so a p-value just below 0.05
  is weak evidence. To repeat it: `python -m quantdesk.forecast_sim --part cndr`.
- **Out of sample:** is a forecast with the signal better than the past mean? The first forecast comes after 1,260 days.
- **Own rows:** the pre-test period and the time before it, 2008, 2020, and before and after the launch of the index on
  2015-08-03. Its earlier history was calculated afterwards. Added after the first result: the pre-test row with
  p = 0.036 is not a finding. It is one of several rows, it decides nothing, and the whole period shows no link.
- **Roll to roll:** the same question once a month, from one third Friday to the next, with the signal of the day before.

## What this cannot show

- **Profit:** CNDR trades at the middle of bid and ask and pays no commissions. A link is not a profit after costs.
- **Small advantages:** see the power table. A "no" does not prove that past prices are useless.
- **Intraday data:** the outcome comes from daily closes. HAR with intraday prices may do better.

## Sources

Opened for this test: [Cboe VIX history](https://www.cboe.com/tradable-products/vix/vix-historical-data/),
[Cboe CNDR methodology](https://cdn.cboe.com/api/global/us_indices/governance/CNDR_Methodology.pdf),
[Cboe realized volatility methodology](https://cdn.cboe.com/resources/indices/documents/RVOL_Methodology.pdf) (the same
21-day formula, looking back) and the
[abstract of Patton (2011)](https://econpapers.repec.org/RePEc:eee:econom:v:160:y:2011:i:1:p:246-256).
Known methods, papers not opened for this test: Corsi (2009) for HAR, Diebold and Mariano (1995), Harvey, Leybourne and
Newbold (1997), Newey and West (1987), Duan (1983), Holm (1979).
