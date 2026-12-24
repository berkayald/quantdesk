"""Command line: ``quantdesk report NASA`` or ``quantdesk report NASA --csv prices.csv``."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

from .data import load_prices
from .report import OptionsConfig, build_report


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="quantdesk", description="Personal quant research desk")
    sub = p.add_subparsers(dest="cmd", required=True)

    rep = sub.add_parser("report", help="indicators, volatility, tests, Monte Carlo (+ options)")
    rep.add_argument("ticker")
    rep.add_argument("--csv", help="read prices from a CSV instead of Yahoo Finance")
    rep.add_argument("--period", default="2y", help="history to download, e.g. 1y, 2y, 5y")
    rep.add_argument("--sims", type=int, default=20000, help="Monte Carlo paths per model")
    rep.add_argument("--expiry", help="option expiry YYYY-MM-DD (enables the option section)")
    rep.add_argument("--iv", type=float, help="at-the-money implied volatility, e.g. 0.51")
    rep.add_argument("--hold", type=int, default=8, help="holding period in trading days")
    rep.add_argument("--out", help="write the Markdown report to this file")

    a = p.parse_args(argv)
    if a.cmd == "report":
        df = load_prices(a.ticker, a.csv, a.period)
        opt = None
        if a.expiry and a.iv:
            opt = OptionsConfig(expiry=date.fromisoformat(a.expiry), iv=a.iv)
        md = build_report(df, a.ticker.upper(), sims=a.sims, opt=opt, hold_trading_days=a.hold).to_markdown()
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(md, encoding="utf-8")
            print(f"Report written to {a.out}")
        else:
            print(md)


if __name__ == "__main__":
    main()
