"""Daily prices of the funds for ``price_action``: loaded, checked by fixed rules and adjusted for dividends."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import forecast_data
from .price_action import BREAKOUT_DAYS, DECISION, ENOUGH, FUNDS, SWEEP_DAYS, Period, Prices, weeks

FIELDS = ("open", "high", "low", "close")
SOURCES: forecast_data.Sources = {
    fund: (f"{fund}.csv", f"yahoo:{fund}", (*FIELDS, "adj close", "volume")) for fund in FUNDS
}
ROUNDING = 1e-4  # a price may be this much outside the range of its day, as a fraction
JUMP = 0.25  # larger daily moves are listed
NO_ROW = "no row for the day"
BAD_PRICE = "price missing, not positive or outside the range of the day"
NO_VOLUME = "no volume"


@dataclass(frozen=True)
class Panel:
    adjusted: Prices  # for signals and returns
    chart: Prices  # split-adjusted only, as on a chart
    issues: dict[str, list[str]]  # rule -> "fund date" of every case from the start of the fund in the test
    reasons: pd.DataFrame  # why a day of a fund is not valid; empty text where it is


def load(root: Path, refresh: bool = False, download=forecast_data._download, now: datetime | None = None):
    """The prices of all funds and one line about each file."""
    return forecast_data.load_series(root / "price-action", SOURCES, (), refresh, download, now)


def common_calendar(series: dict[str, pd.DataFrame]) -> tuple[pd.DatetimeIndex, list[pd.Timestamp]]:
    """Days on which at least half of the funds that exist have a row, and the days left out."""
    present = pd.DataFrame({fund: pd.Series(True, index=df.index) for fund, df in series.items()}).notna().sort_index()
    exists = pd.DataFrame({fund: present.index >= df.index[0] for fund, df in series.items()}, index=present.index)
    enough = present.sum(axis=1) * 2 >= exists.sum(axis=1)
    return pd.DatetimeIndex(present.index[enough]), list(present.index[~enough])


def build(series: dict[str, pd.DataFrame], starts: dict[str, str] = FUNDS) -> Panel:
    """Check every day and adjust open, high and low with the factor of the close.

    A day that breaks a rule stays in the calendar but is not used, neither for signals nor in the days a rule
    looks back on. Nothing is corrected or filled in.
    """
    calendar, dropped = common_calendar(series)
    raw = {
        field: pd.DataFrame({fund: df[field].reindex(calendar) for fund, df in series.items()})
        for field in (*FIELDS, "adj close", "volume")
    }
    listed = pd.DataFrame({fund: calendar.isin(df.index) for fund, df in series.items()}, index=calendar)
    opened, high, low, close = (raw[f] for f in FIELDS)
    priced = pd.DataFrame(True, index=calendar, columns=list(series))
    for field in (*FIELDS, "adj close"):
        priced &= (raw[field] > 0) & (raw[field] < float("inf"))
    top, bottom = np.maximum(opened, close), np.minimum(opened, close)
    consistent = (high >= top * (1 - ROUNDING)) & (low <= bottom * (1 + ROUNDING))
    traded = raw["volume"] > 0
    valid = priced & consistent & traded

    factor = (raw["adj close"] / close).where(valid)
    adjusted = Prices(*(raw[f] * factor for f in FIELDS), valid)
    chart = Prices(*(raw[f] for f in FIELDS), valid)

    started = pd.DataFrame({f: calendar >= pd.Timestamp(starts[f]) for f in series}, index=calendar)
    move = (adjusted.close.ffill().pct_change(fill_method=None)).where(valid)

    def few(days: int) -> pd.DataFrame:
        return valid.rolling(days).sum().shift(1) < ENOUGH * days - 1e-9

    def cases(where: pd.DataFrame) -> list[str]:
        found = (where & started).stack()
        return [f"{fund} {day.date()}" for day, fund in found[found].index]

    broken = {
        NO_ROW: ~listed,
        BAD_PRICE: listed & ~(priced & consistent),
        NO_VOLUME: listed & priced & consistent & ~traded,
    }
    reasons = pd.DataFrame("", index=calendar, columns=list(series))
    for reason, where in broken.items():
        reasons = reasons.mask(where, reason)
    issues = {
        **{reason: cases(where) for reason, where in broken.items()},
        f"fewer than {ENOUGH:.0%} valid days in the {SWEEP_DAYS} days before": cases(few(SWEEP_DAYS)),
        f"fewer than {ENOUGH:.0%} valid days in the {BREAKOUT_DAYS} days before": cases(few(BREAKOUT_DAYS)),
        f"moved more than {JUMP:.0%} in a day (kept)": cases(move.abs() > JUMP),
        "day left out, because most funds have no row": [str(d.date()) for d in dropped],
        "history starts after the date fixed for the test": [
            f"{fund} {df.index[0].date()}" for fund, df in series.items() if df.index[0] > pd.Timestamp(starts[fund])
            + pd.Timedelta(days=7)
        ],
    }  # fmt: skip
    return Panel(adjusted, chart, issues, reasons)


def broken_weeks(panel: Panel, period: Period = DECISION, starts: dict[str, str] = FUNDS) -> list[tuple[str, ...]]:
    """Every week that K1 loses to a bad price: fund, first day of the week, what is lost, the bad day and why.

    A week is **left out** if the first open of the week or of the next week is not valid: its return cannot be
    measured. It has **no signal** if the first open two weeks before or the last close of the week before is not
    valid. Only the rules for single days make a price invalid; a large move alone never does.
    """
    calendar = panel.reasons.index
    first, last = weeks(calendar)
    out = []
    for fund in panel.reasons:
        reason = panel.reasons[fund].to_numpy()
        begin = max(pd.Timestamp(starts[fund]), pd.Timestamp(period[0]))
        for j in range(len(first) - 1):
            if calendar[first[j]] < begin or calendar[first[j + 1]] > pd.Timestamp(period[1]):
                continue
            lost = [("left out", first[j]), ("left out", first[j + 1])]
            if j >= 2:
                lost += [("no signal", first[j - 2]), ("no signal", last[j - 1])]
            for effect in ("left out", "no signal"):
                days = sorted({day for e, day in lost if e == effect and reason[day]})
                if days:
                    why = "; ".join(f"{calendar[day].date()} {reason[day]}" for day in days)
                    out.append((fund, str(calendar[first[j]].date()), effect, why))
    return out
