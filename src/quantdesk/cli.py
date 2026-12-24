"""Command line: ``quantdesk report NASA`` or ``quantdesk report NASA --csv prices.csv``."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import pandas as pd

from .data import load_prices
from .report import OptionsConfig, build_report
from .rotation import to_markdown as rotation_markdown


def _volatility(text: str) -> float:
    """An argparse type: volatility as a fraction; values above 5 are most likely meant as percent."""
    value = float(text)
    if not 0 < value <= 5:
        raise argparse.ArgumentTypeError(f"must be above 0 and at most 5, where 0.51 means 51%; got {text}")
    return value


def _number(kind, low):
    """An argparse type: a number of ``kind`` that is at least ``low``."""

    def parse(text: str):
        value = kind(text)
        if not value >= low:
            raise argparse.ArgumentTypeError(f"must be at least {low}, got {text}")
        return value

    parse.__name__ = kind.__name__  # used by argparse in "invalid int value"
    return parse


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="quantdesk", description="Personal quant research desk")
    sub = p.add_subparsers(dest="cmd", required=True)

    rep = sub.add_parser("report", help="indicators, volatility, tests, Monte Carlo (+ options)")
    rep.add_argument("ticker")
    rep.add_argument("--csv", help="read prices from a CSV instead of Yahoo Finance")
    rep.add_argument("--period", default="2y", help="history to download, e.g. 1y, 2y, 5y")
    rep.add_argument("--sims", type=_number(int, 1), default=20000, help="Monte Carlo paths per model")
    rep.add_argument("--expiry", type=date.fromisoformat, help="option expiry YYYY-MM-DD (option section, needs --iv)")
    rep.add_argument("--iv", type=_volatility, help="at-the-money implied volatility, e.g. 0.51")
    rep.add_argument(
        "--half-spread", type=_number(float, 0), default=0.05, help="half the bid/ask spread per option, in dollars"
    )
    rep.add_argument(
        "--commission", type=_number(float, 0), default=0.65, help="commission per option contract, in dollars"
    )
    rep.add_argument("--hold", type=_number(int, 1), default=8, help="holding period in trading days")
    rep.add_argument("--out", help="write the Markdown report to this file")

    rot = sub.add_parser("rotation", help="rank themes by momentum and backtest the rule")
    rot.add_argument("--csv", required=True, help="closing prices: a date column, then one column per theme")
    rot.add_argument("--benchmark", default="SPY", help="column used as the benchmark, not as a theme")
    rot.add_argument("--top", type=int, default=2, help="number of themes to hold")
    rot.add_argument("--cost-bps", type=_number(float, 0), default=15.0, help="cost per unit traded, in basis points")
    rot.add_argument("--out", help="write the Markdown report to this file")

    a = p.parse_args(argv)
    if a.cmd == "report":
        if (a.expiry is None) != (a.iv is None):
            p.error("the option section needs both --expiry and --iv")
        df = load_prices(a.ticker, a.csv, a.period)
        opt = None
        if a.expiry is not None:
            opt = OptionsConfig(
                expiry=a.expiry, iv=a.iv, half_spread=a.half_spread, commission=a.commission
            )
        md = build_report(df, a.ticker.upper(), sims=a.sims, opt=opt, hold_trading_days=a.hold).to_markdown()
    else:
        prices = pd.read_csv(a.csv, index_col=0, parse_dates=True).sort_index()  # many files are newest first
        if a.benchmark not in prices:
            p.error(f"benchmark column {a.benchmark!r} is not in {a.csv}")
        md = rotation_markdown(prices.drop(columns=a.benchmark), prices[a.benchmark], a.top, a.cost_bps)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(md, encoding="utf-8")
        print(f"Report written to {a.out}")
    else:
        print(md)


if __name__ == "__main__":
    main()
