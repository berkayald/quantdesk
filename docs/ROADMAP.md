# Roadmap

Dates are a plan, not a promise. Each release is small, tested and tagged.

| Release | Target | Scope |
|---|---|---|
| v0.1 | Jan 2027 | Report engine: indicators, volatility, GARCH, tests, Monte Carlo, option scan, CLI |
| v0.2 | Jan 2027 | Interactive Brokers API (`ib_async`): live option chains with real bid/ask and IV, current positions and portfolio Greeks |
| v0.3 | Feb 2027 | News module: GDELT tone and volume, Finnhub company news, FinBERT/LLM sentiment scores |
| v0.4 | Mar-Apr 2027 | Thesis study: do news features improve GARCH/HAR volatility forecasts? Walk-forward tests, Diebold-Mariano, LSEG Workspace data |
| v1.0 | May-Jun 2027 | Thesis/paper draft, documented results, polished package |

## Architecture

```
Data  ->  Storage  ->  Models  ->  Validation  ->  Outputs
IBKR      DuckDB       GARCH/HAR   walk-forward    report CLI
GDELT     Parquet      IV surface  costs           daily brief
Finnhub                Monte Carlo DM tests        positions + Greeks
FRED                   options     (thesis core)
LSEG                   sentiment
```
