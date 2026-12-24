---
name: theme-rotation
description: Rank investment themes by momentum, backtest the rotation rule against simple alternatives and report the result honestly. Use for "which sector or theme is money moving into?" or a monthly rotation check.
---

# Theme rotation

Answer two questions, in this order: does the rule add anything, and what does it say today?

## Steps

1. **Fix the theme list first.** Write it down before looking at returns. Adding a theme because it
   just went up builds hindsight into the test.
2. **Get daily closes** for one fund per theme plus a broad benchmark, at least three years, adjusted
   for splits. Save them as a CSV: a date column, then one column per theme and the benchmark.
   Drop today's unfinished bar.
3. **Run** `quantdesk rotation --csv themes.csv --benchmark SPY --top 2`.
4. **Judge the rule before quoting the signal.**
   - Compare return, volatility, Sharpe ratio and maximum drawdown with the benchmark and with holding
     all themes equally. A higher return with twice the volatility is not better.
   - If the ranking beats fewer than 95% of random picks, say it may be luck.
   - Try other lookbacks and other values of `--top`. If the result depends on one setting, say so.
5. **Report today's ranking**, which themes are above their 200-day average, and the cash share.
6. **Check that the fund can be bought.** Retail investors in the EU usually need a UCITS fund; the US
   fund is then only the signal. Use the bid/ask spread of the fund actually traded as the cost.

## Rules

- Never place an order. The user decides and trades.
- Never show only the best variant. State how many were tried.
- Say that the themes were chosen today, so the past result is flattered.
- Keep account numbers, positions and licensed price data out of the repository.
