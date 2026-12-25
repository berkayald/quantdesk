"""Command line: ``quantdesk report NASA``, ``quantdesk rotation --csv prices.csv``, ``quantdesk capture SPY``."""

from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import date
from pathlib import Path

import pandas as pd

from . import forecast_data, forecast_report, ibkr, price_action_data, price_action_report, storage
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


def _underlying(text: str) -> ibkr.Underlying:
    try:
        return ibkr.Underlying.parse(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def _step(text: str) -> tuple[str, float]:
    try:
        return ibkr.parse_step(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def _capture(p: argparse.ArgumentParser, a: argparse.Namespace) -> int:
    try:
        strikes = ibkr.parse_strikes(*a.strikes)
        root = a.data if a.dry_run else storage.data_dir(a.data)  # before connecting, so that nothing is lost
    except ValueError as exc:
        p.error(str(exc))
    if len({u.symbol for u in a.underlyings}) < len(a.underlyings):
        p.error("an underlying is listed twice")
    if unknown := {symbol for symbol, _ in a.step} - {u.symbol for u in a.underlyings}:
        p.error(f"--step names underlyings that are not captured: {', '.join(sorted(unknown))}")
    if a.lines <= len(a.underlyings):
        p.error(f"--lines must be above the number of underlyings ({len(a.underlyings)}), which use one line each")
    try:
        with ibkr.single_capture():
            ib = ibkr.connect(a.host, a.port, a.client_id, a.rate)
            try:
                return ibkr.run(
                    ibkr.Desk(ib, lines=a.lines), a.underlyings, days=a.days, strikes=strikes,
                    steps=dict(a.step), max_contracts=a.max_contracts, max_total=a.max_total,
                    dry_run=a.dry_run, root=root,
                )  # fmt: skip
            finally:
                ib.disconnect()
    except ImportError:
        print('ERROR ib_async is missing: pip install -e ".[ibkr]"', file=sys.stderr)
    except (RuntimeError, OSError, asyncio.TimeoutError) as exc:
        print(f"ERROR {exc or 'no answer from TWS'}", file=sys.stderr)
        if isinstance(exc, (ConnectionError, TimeoutError, asyncio.TimeoutError)):
            print(f"Is TWS running, with its API switched on at port {a.port}? See docs/IBKR.md.", file=sys.stderr)
    return 1


def _fixed_test(p: argparse.ArgumentParser, a: argparse.Namespace, data, report) -> str | None:
    try:
        root = storage.data_dir(a.data)
    except ValueError as exc:
        p.error(str(exc))
    try:
        series, notes = data.load(root, refresh=a.refresh)
        return report.run(series, notes)
    except ValueError as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return None


def main(argv: list[str] | None = None) -> int:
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

    cap = sub.add_parser("capture", help="record option chains from Interactive Brokers (read-only)")
    cap.add_argument("underlyings", nargs="+", type=_underlying, help="SPY, or an index such as SPX:IND:CBOE")
    cap.add_argument(
        "--days", nargs="+", type=_number(int, 0),
        help=f"take the expiry closest to each number of days, not the next {ibkr.MONTHS} standard monthly ones",
    )  # fmt: skip
    cap.add_argument(
        "--strikes", nargs=2, type=float, default=ibkr.STRIKES, metavar=("LOW", "HIGH"), help="fractions of the price"
    )
    cap.add_argument(
        "--step", nargs="+", type=_step, default=[], metavar="SYMBOL=STEP",
        help="record only strikes that are multiples of the step (default: "
        + ", ".join(f"{symbol}={step:g}" for symbol, step in ibkr.STEPS.items()) + "; others every listed strike)",
    )  # fmt: skip
    cap.add_argument(
        "--max-contracts", type=_number(int, 1), default=ibkr.MAX_CONTRACTS,
        help="download no new contracts if an underlying has more new ones",
    )  # fmt: skip
    cap.add_argument(
        "--max-total", type=_number(int, 1), default=ibkr.MAX_TOTAL,
        help="all contracts of an underlying; above it the new ones farthest from the price are skipped",
    )  # fmt: skip
    cap.add_argument("--dry-run", action="store_true", help="show expiries, contracts and time, but no option prices")
    cap.add_argument("--data", help=f"data folder outside any repository (default: {storage.ENV_VAR})")
    cap.add_argument("--lines", type=_number(int, 2), default=ibkr.LINES, help="market data lines used at a time")
    cap.add_argument("--rate", type=_number(int, 1), default=ibkr.RATE, help="requests per second")
    cap.add_argument("--host", default="127.0.0.1")
    cap.add_argument("--port", type=int, default=7497, help="7497 for a paper account in TWS, 7496 for a live one")
    cap.add_argument("--client-id", type=_number(int, 1), default=71, help="any number from 1, unique in TWS")

    for name, text in (
        ("forecast-test", "is our 21-day volatility forecast better than the VIX?"),
        ("price-action-test", "do three price rules on 25 funds earn more than ordinary days, after costs?"),
    ):
        test = sub.add_parser(name, help=text)
        test.add_argument("--data", help=f"data folder outside any repository (default: {storage.ENV_VAR})")
        test.add_argument("--refresh", action="store_true", help="download again instead of using the saved files")
        test.add_argument("--out", help="write the Markdown report to this file")

    a = p.parse_args(argv)
    if a.cmd == "capture":
        return _capture(p, a)
    if a.cmd in ("forecast-test", "price-action-test"):
        modules = (forecast_data, forecast_report) if a.cmd == "forecast-test" else (
            price_action_data, price_action_report
        )  # fmt: skip
        md = _fixed_test(p, a, *modules)
        if md is None:
            return 1
    elif a.cmd == "report":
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
    return 0


if __name__ == "__main__":
    sys.exit(main())
