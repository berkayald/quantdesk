# quantdesk: working rules

Python research package for options, volatility and theme analysis. The plan is in `docs/ROADMAP.md`,
the learning tasks in `docs/LEARNING.md`, what has shipped in `CHANGELOG.md`.

## Commands

```bash
pip install -e ".[data,dev]"
ruff check .
pytest -q
```

## How to work

- One task, one branch, one pull request. Never push to `main`; the owner merges.
- Work only on the current release in the roadmap. If something is missing there, say so and stop.
- Every new function has a test. Prefer checks against theory: put-call parity, a closed form, a known limit.
- Tests never need the network, a broker or an account. Use synthetic data or a fake client.
- An item counts as done only when it is on `main` with passing tests. Update `CHANGELOG.md` and the
  "Where each building block lives" table in the same pull request.

## Quant rules

- No look-ahead: a signal from the close of day t trades at t+1 or later. Test it by changing future data.
- Costs are part of the result. For options, use real bid/ask spreads and say when a quote is a model price.
- Compare with a simple benchmark, report how many variants were tried, and state what the data cannot show.
- Do not write that a strategy works because its backtest is positive.

## Never

- Place, prepare or change an order, or write code that does so.
- Commit account numbers, positions, keys, licensed price data or course material. This repository is public.
