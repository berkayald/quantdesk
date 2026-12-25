# Forecast test: 21-day volatility of the S&P 500 against the VIX

**No.** There is no evidence that we forecast the volatility of the S&P 500 better than the VIX.

Mean QLIKE gain of HAR+VIX over the adjusted VIX: 0.00237 (0.74% of its loss), t = 0.25, p = 0.802. A yes needs a positive gain, p < 0.05 and t above 1.9603.
In simulations a gain of about 7% of the adjusted VIX loss is found with 80% probability; a smaller one may be missed.

## Mean QLIKE by period (lower is better)

| Period | Days | raw VIX | adjusted VIX | HAR | GARCH | HAR+VIX | Gain of HAR+VIX over adjusted VIX | t | p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| whole period | 6764 | 0.3207 | 0.3204 | 0.3490 | 0.3381 | 0.3180 | +0.00237 | 0.25 | 0.802 |
| before the pre-test (outcome over by 2023-12-20) | 6010 | 0.3211 | 0.3243 | 0.3546 | 0.3385 | 0.3223 | +0.00197 | 0.19 | 0.852 |
| pre-test period, 2023-12-21 to 2026-11-23 | 733 | 0.3234 | 0.2969 | 0.3126 | 0.3426 | 0.2912 | +0.00571 | 0.46 | 0.648 |
| 2008 | 253 | 0.4526 | 0.8182 | 0.6100 | 0.5005 | 0.6800 | +0.13824 |  |  |
| 2020 | 253 | 1.4496 | 2.0594 | 2.6383 | 1.9412 | 2.2421 | -0.18273 |  |  |
| without 2008 and 2020 | 6258 | 0.2697 | 0.2299 | 0.2459 | 0.2668 | 0.2256 | +0.00436 |  |  |

The pre-test of 2026-12-24 had already shown the result for its period, so only the row before it is new
evidence. The decision uses the whole period, as fixed in advance. No p-value is given for single years: a
year has only 12 periods without overlap.

## Side results (they do not change the answer)

| Against the adjusted VIX | Gain | t | p | p after Holm |
| --- | --- | --- | --- | --- |
| HAR | -0.02866 | -1.23 | 0.220 | 0.440 |
| GARCH | -0.01778 | -0.99 | 0.321 | 0.440 |

- VIX of the day before in both models (the VIX closes at 16:15, the S&P 500 at 16:00 New York time): gain +0.00956, t = 0.95, p = 0.344, 6763 days.
- 21 series without overlap: HAR+VIX is better in 14, with p < 0.05 in 0.
- Mean squared error of the variance: raw VIX 0.003481, adjusted VIX 0.003511, HAR 0.003493, GARCH 0.004363, HAR+VIX 0.003372.

## Does the gap between the VIX and the forecast predict CNDR?

**No evidence** that the gap predicts the CNDR excess return of the next 21 days.

| Period | Observations | Slope | t | p |
| --- | --- | --- | --- | --- |
| whole period | 6757 | +0.0036 | 0.60 | 0.546 |
| before the pre-test (outcome over by 2023-12-20) | 6003 | +0.0015 | 0.24 | 0.810 |
| pre-test period, 2023-12-21 to 2026-11-23 | 732 | +0.0305 | 2.11 | 0.036 |
| 2008 | 253 | +0.0165 |  |  |
| 2020 | 251 | +0.0097 |  |  |
| without 2008 and 2020 | 6253 | +0.0025 |  |  |
| before the launch of CNDR (outcome over by 2015-08-02) | 3897 | +0.0044 | 0.52 | 0.602 |
| from the launch of CNDR on | 2838 | -0.0012 | -0.13 | 0.893 |
| from roll to roll, once a month | 321 | +0.0008 | 0.09 | 0.930 |

Out of sample the signal changes the squared error by +0.76% against the past mean (negative means better).

CNDR trades at the middle of bid and ask without commissions, and its history before 2015-08-03 was
calculated afterwards. A link here is not a profit after costs.

## Data

- GSPC.csv: 9313 days, 1990-01-02 to 2026-12-23, sha256 7deb2f3aeb4f
- VIX_History.csv: 9344 days, 1990-01-02 to 2026-12-23, sha256 b84081bb821b
- CNDR_History.csv: 10201 days, 1986-06-20 to 2026-12-23, sha256 0799fc334222
- IRX.csv: 9282 days, 1990-01-02 to 2026-12-23, sha256 eea596c942de
- SPX_stooq.csv: not available
- daily range missing, zero or inconsistent: 0 days
- S&P 500 close missing on a day with a VIX: 35 days (2004-06-11, 2022-05-30, 2022-06-20, 2022-07-04, 2022-09-05, 2022-11-24, 2023-01-16, 2023-02-20, 2023-05-29, 2023-06-19 and 25 more)
- VIX missing on a day with an S&P 500 close: 4 days (1991-03-01, 1997-01-31, 1997-11-26, 1999-12-31)
- variance of the next 21 days is zero: 0 days
- forecast days without an outcome, or left out by these rules: 21, among them the last 21
- signal days without a CNDR value or interest rate, or whose return is not over: 28
- GARCH fits that did not converge: 0
- could not be checked with a second source

## How many things were tried

5 models, 1 main comparison, 2 side comparisons, 1 check with yesterday's VIX and 9 regressions on CNDR. All were fixed in advance.
Before that, the pre-test of 2026-12-24 had tried 5 forecasts, 1 comparison of HAR+VIX with the adjusted VIX
and 1 regression on CNDR, on data that the period since 2023-12-21 covers again.

Code: 0ba4f088646a108f4d32f49bf53fabf088ea2cd3
