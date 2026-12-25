# Price action test: do three price rules earn more than ordinary days?

Three simple rules from common technical analysis, bought at the open after the signal and charged with costs. This page
fixes the rules, the funds, the measures and the answer. It was written before the code was run on real data. Later
changes are marked as "after seeing the result".

Result of attempt 1, code dab576e: **no evidence** for any of the three rules ([report](results/price-action-test-1.md)).
How to read it:

- K1 and K3 lie below zero with their whole 95% interval only after costs. Before costs neither differs significantly
  from ordinary days (Holm-corrected p of 0.42 and 0.70), so the opposite of the rule is no finding either.
- K2 has a small gain before costs that chance explains well (p = 0.71). An advantage below 0.61% per trade is often missed.

This is a side question of v0.4. The rules forecast direction, which the main plan avoids. A "yes" passes none of the
three gates in the [roadmap](ROADMAP.md).

```bash
pip install -e ".[data]"
quantdesk price-action-test --data "C:\quant-data" --out report.md
```

The prices are downloaded once into the data folder, outside the repository, and read from there afterwards. The report
holds summary numbers only, the dates and checksums of the files and the commit of the code. The first result goes into
the repository in its own pull request, also when it is negative.

## The rule for the answer

Only 2000 to 2020 decides. A rule gets a **yes** if all three hold:

1. The mean excess return after costs is above zero.
2. The two-sided p-value of this result after costs, corrected with Holm's method for three rules, is below **0.05**
   (see "Testing the test").
3. The mean excess return after costs stays above zero whichever of the three subperiods is left out. The mean of
   ordinary days is then computed from the other two.

Otherwise the report says **no evidence**. A rule is called **significantly worse** only on the result before costs: it
must be below zero with its own Holm-corrected p below the same level. A rule without any effect loses the costs, and that
is no finding.

Results before and after costs stand side by side with 95% intervals. For K3 we expect no advantage, but this cannot be
proved. The interval shows how large an advantage is still possible.

## The rules

Everything is known at the close of day t. Only buying is tested, without stops or targets.

| Rule | Signal | In | Out |
|---|---|---|---|
| K1 weekly close | The last close of the week is above the first open of the week before | First open of the next week | First open of the week after; with a new signal the position stays open |
| K2 sweep of the low | The low is below the lowest low of the 20 days before; the close is above that low and above the middle of the day's range | Open of t+1 | Close of t+10 |
| K3 breakout | The close is above the highest high of the 60 days before | Open of t+1 | Close of t+10 |

- Each rule has one setting (one week, 20 days, 60 days). No other value is tried. K2 and K3 share the 10 days.
- Weeks in a row with a K1 signal are one position. In K2 and K3 a new signal during an open trade does not count.
- A comparison needs a difference of at least 0.01%, so that rounding of the adjusted prices never makes a signal.

## The funds

25 funds, chosen before any result was seen: founded by the end of 2004 and following one US sector, a large country, gold
or US bonds.

| Group | Funds | First trade |
|---|---|---|
| US sectors (9) | XLB, XLE, XLF, XLI, XLK, XLP, XLU, XLV, XLY | January 2000 |
| Countries (9) | EWA, EWC, EWG, EWH, EWJ, EWL, EWQ, EWU, EWW | January 2000 |
| Countries (3) | EWY, EWT, EWZ | January 2002 |
| Bonds (3) | TLT, IEF, LQD | January 2004 |
| Gold (1) | GLD | January 2006 |

A fund starts in the first January after at least one full year, but not before 2000. XLRE (2015) and XLC (2018) are too
young. The source is Yahoo Finance.

**Rules for bad data.** The calendar is the days on which at least half of the funds that exist have a row. Nothing is
corrected or filled, and the report counts and names the days.

| Case | What happens |
|---|---|
| Price missing, not positive, or open or close outside the range of the day by more than 0.01% | The day gives no signal and is not looked at by any rule |
| No volume | The same: the price may be old |
| Fewer than 90% valid days in the 20 or 60 days before | No signal |
| No valid price to get in or out | The trade is left out. In K1 only that week is left out: the position counts as closed before and opened again after it, with costs |
| Move of more than 25% in a day | Listed, because it may be an error, but kept |
| The same date twice with different values | The program stops |
| The current day in New York | Never saved, because it may not be over |

**A broken week in K1** is fixed as follows. The report lists every one with fund, date and reason.

- **Left out:** the open of the first day of the week or of the next week is not valid by the table above, so the return of
  the week cannot be measured. This holds for ordinary weeks too.
- **No signal:** the first open two weeks before or the last close of the week before is not valid.
- A bad price on any other day of the week does not matter. A large move alone never makes a price invalid.

**Dividends and splits.** All four prices of a day are multiplied by the adjusted close divided by the close.

- Within a day nothing changes, so "upper half of the day" is not affected.
- Between days it matters: a dividend lowers the price by itself. Without the adjustment this looks like a new low in K2
  and like weakness in K1 and K3, most of all in bond and utility funds.
- Old adjusted highs are lower than on a chart, so K3 can give a signal a little earlier.
- There is no look-ahead: a later dividend scales all earlier prices by the same factor and changes no comparison.

A side check takes the signals from chart prices, which are adjusted for splits only.

## The measure

**Excess return before costs:** the return of a trade less the mean return of the same length over all days of the same
fund in the same period. The result of a rule is the plain mean over all trades. A trade counts if it starts and ends in
the period.

**K1 is measured in weeks,** from the first open of a week to the first open of the next. Every week that is held is one
observation. Ordinary weeks and shifted signals use the same measure.

**Costs:** 0.20% for buying and selling together, an assumption. K2 and K3 pay it for every trade. K1 pays half when a
position is opened and half when it is closed, nothing in between. The report also shows the cost at which nothing is
left.

**Days with a signal belong to the ordinary days,** because they do in the shift test too. For K2 and K3 this makes the
difference a little smaller. For K1 it more than halves it: if 59% of the weeks have a signal, the excess return is only
41% of the difference between weeks with and without one. The report shows that difference as well, before costs.

## The shift test

The signals of all funds are moved by the same number of days (K1: weeks) within 2000 to 2020, from the end to the start,
for every possible number. So the funds still move together and signals still come in clusters. A signal that lands where
the fund did not exist yet, or too close to the end, does not count.

Not the means are compared but the means divided by their standard errors, because K2 comes mostly on volatile days and K3 on
calm ones. The standard error adds up all funds of a day first (Driscoll and Kraay, 1998) and uses Newey-West weights with
20 lags for the overlapping trades of K2 and K3. Weeks do not overlap, so K1 has none. It contains the uncertainty of the
trades and that of the ordinary days they are compared with; "Testing the test" shows why the second part is needed.

```
t before costs = f / SE         t after costs = (f - c) / SE         t[k] = f[k] / SE[k]
p(t) = (1 + number of shifts k with |t[k]| >= |t|) / (1 + number of shifts)
```

- `f` is the mean excess return before costs and `SE` its standard error. `f[k]` and `SE[k]` belong to the signals moved
  by k, **always without costs**.
- `c` is the mean cost per observation: 0.20% in K2 and K3; in K1 0.20% times positions divided by weeks held.
- **For "yes"** p uses the t after costs. Taking costs off the shifted results too would cancel them out. If `f - c` is not
  above zero, p is 1. Otherwise a rule that loses only the costs could make Holm's correction easier for the others.
- **For "significantly worse"** p uses the t before costs.
- The 95% interval is `f` (or `f - c`) plus and minus the 95% point of `|t[k]|` times `SE`.

## Periods and side checks

None of these changes the answer: 2000-2006, 2007-2013 and 2014-2020 each with its own ordinary days and shifts; from 2021
on; before 2022; the whole period; signals from chart prices; getting in at the close instead of the open, because old
opening prices may be unreliable (K1: from first close to first close); costs of 0.10% and 0.40%; the groups of funds.

## What was known beforehand

On 2026-12-24 a pre-test tried six rules on 9 stocks and funds, with prices from 2021 to 2026 and returns over 21 days:

| Rule | Difference in points | p |
|---|---|---|
| Breakout | -0.7 | 0.37 |
| Breakout with volume | -0.2 | 0.87 |
| Sweep of the low | +1.5 | 0.13 |
| Sweep of the low in an uptrend | +1.2 | 0.31 |
| Engulfing candle | +1.4 | 0.29 |
| Gap up | +0.5 | 0.51 |

None was significant. The sweep looked best of the six, so 2021 to 2026 may flatter K2. That is why these years do not
count for the answer. Also counted beforehand: on closes of the S&P 500 from 2000 to 2020, about 59% of the weeks have a K1
signal. No returns were looked at.

## Testing the test

`python -m quantdesk.price_action_sim` runs the same code on invented prices of the 25 funds from 2000 to 2020. Each fund
follows a common market and moves of its own. Volatility is persistent and rises after losses. Open, high and low come from
steps within the day. The expected return is always the same, so no rule can work. Each history uses 999 random shifts
instead of all.

Run it with `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`; it uses at most four workers unless told otherwise.

**False alarms.** 2,000 histories per world and set. An alarm is a Holm-corrected p below 0.05 for at least one of the three
rules, up or down, without costs. The brackets hold the 95% interval (Wilson).

| World | First version of the error | Corrected error, same histories | Corrected error, new histories |
|---|---|---|---|
| normal | 7.8% (6.7% to 9.1%) | 3.25% (2.56% to 4.12%) | 3.15% (2.47% to 4.01%) |
| more persistent volatility | 5.7% (4.8% to 6.8%) | 2.85% (2.21% to 3.67%) | 2.95% (2.29% to 3.79%) |
| funds move more together | 7.0% (6.0% to 8.2%) | 3.35% (2.65% to 4.23%) | 2.80% (2.16% to 3.62%) |

A false **yes** needs a positive result after costs too. Its share on the new histories was 0.00%, 0.00% and 0.05%, with
intervals that end at 0.19%, 0.19% and 0.28%. The third condition of the rule is not applied here, so the true share is
lower still. One rule alone, without Holm, had p below 0.05 in 3.7% to 5.1% of the new histories.

**The cause.** The first version of the standard error contained only the uncertainty of the trades, not that of the ordinary
days. K1 and K3 come mostly on calm days, so their error came out too small when volatility is persistent: alone they gave
8% to 11% false alarms. With constant volatility, or with the corrected error, they are near 5%. The common movement of the
funds was not the cause.

**The level** was to be 0.05, or lower until no world has more than 5% false alarms. With the corrected error no lowering
was needed. The error and the level were fixed before any real price was loaded.

**At the border.** The false yes above says little about the border, because a rule without any advantage first has to
make up its costs. So each rule also got an advantage that raises its result before costs by exactly the costs: after costs
nothing is left, and every yes is false. 2,000 further new histories per world, level 0.05, all three rules at the border at
once, each in its own copy of the history.

| World | K1, K2, K3 alone, p below 0.05 | At least one false yes after Holm, p only | At least one false yes by the whole rule |
|---|---|---|---|
| normal | 1.5%, 2.9%, 0.9% | 1.35% (0.93% to 1.96%) | 1.25% (0.85% to 1.84%) |
| more persistent volatility | 1.9%, 3.1%, 0.7% | 1.40% (0.97% to 2.02%) | 1.40% (0.97% to 2.02%) |
| funds move more together | 2.1%, 2.2%, 1.4% | 1.65% (1.18% to 2.31%) | 1.65% (1.18% to 2.31%) |

This is below 5% in every world. It is also below 2.5%, the most to expect from a two-sided test in which only gains count.
The mean result after costs was not exactly zero: up to 0.004% per week below it for K1, up to 0.014% per trade above it
for K2 and up to 0.016% below it for K3. The same small shifts appear without any advantage, probably because
a rise lifts the mean of the fund's ordinary days too, so signals after rises look slightly worse and signals after falls
slightly better.

**Power** at the fixed level of 0.05. 500 histories of the normal world; one rule at a time has an advantage. The last column
is the share of histories with a yes by the whole rule. Per fund and year means the result per trade (K1: per week held)
times the trades of one fund in a year: about 28 weeks for K1, 5 trades for K2 and 6 for K3.

| Rule | Before costs | After costs | After costs per fund and year | Yes |
|---|---|---|---|---|
| K1 weekly close | 0.09% | 0.03% | 0.7% | 2.4% |
| K1 weekly close | 0.13% | 0.07% | 2.0% | 15.8% |
| K1 weekly close | 0.18% | 0.12% | 3.3% | 53.8% |
| K1 weekly close | 0.22% | 0.16% | 4.6% | 88.2% |
| K1 weekly close | 0.29% | 0.23% | 6.5% | 99.4% |
| K1 weekly close | 0.36% | 0.30% | 8.5% | 100.0% |
| K2 sweep of the low | 0.33% | 0.13% | 0.7% | 5.6% |
| K2 sweep of the low | 0.50% | 0.30% | 1.5% | 23.2% |
| K2 sweep of the low | 0.66% | 0.46% | 2.3% | 56.8% |
| K2 sweep of the low | 0.82% | 0.62% | 3.1% | 81.2% |
| K2 sweep of the low | 1.02% | 0.82% | 4.1% | 95.6% |
| K2 sweep of the low | 1.23% | 1.03% | 5.1% | 99.2% |
| K3 breakout | 0.29% | 0.09% | 0.5% | 0.8% |
| K3 breakout | 0.44% | 0.24% | 1.4% | 14.6% |
| K3 breakout | 0.60% | 0.40% | 2.3% | 63.2% |
| K3 breakout | 0.75% | 0.55% | 3.2% | 91.2% |
| K3 breakout | 0.94% | 0.74% | 4.4% | 98.6% |
| K3 breakout | 1.14% | 0.94% | 5.5% | 100.0% |

The smallest advantage after costs that is found with 80% probability, interpolated from the table:

| Rule | Per trade or week held | Per fund and year |
|---|---|---|
| K1 weekly close | 0.15% | 4.3% |
| K2 sweep of the low | 0.61% | 3.1% |
| K3 breakout | 0.49% | 2.9% |

A smaller advantage is often missed, so "no evidence" does not mean "no advantage". The report puts the 95% interval and
this smallest advantage beside every "no evidence". The level is not raised to gain power.

## What this cannot show

- **Single stocks:** the result is about broad funds.
- **Funds that no longer exist:** all 25 still trade today. The effect is smaller than with stocks, but not zero.
- **Real costs:** 0.20% is an assumption. Around 2000 the spreads of country funds may have been wider.
- **A trained eye:** only the rules as written are tested, not somebody who reads a chart.

## Sources

- Founding dates: [iShares product list](https://ishares.com/us/products/etf-product-list),
  [sector funds](https://www.etfaction.com/the-ultimate-trading-tools-an-etf-story-about-the-select-sector-spdrs/),
  [history of ETFs](https://etfdb.com/etf-industry/a-brief-history-of-etfs/) (GLD)
- Adjusted prices: [Yahoo](https://help.yahoo.com/kb/SLN28256.html)
- Known methods, papers not opened for this page: Driscoll and Kraay (1998), Newey and West (1987), Holm (1979)
