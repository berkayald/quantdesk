"""Three price rules on a fixed list of funds: trades, excess return, costs and a test by shifting the signals.

All rules were fixed before the first run on real data; ``docs/PRICE_ACTION_TEST.md`` explains them. Tables have
one row per trading day of the common calendar (or per week) and one column per fund.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .evaluation import holm

# fund -> first day on which a trade may start: the first January after at least one full year, never before 2000
FUNDS = {
    **dict.fromkeys(("XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"), "2000-01-01"),
    **dict.fromkeys(("EWA", "EWC", "EWG", "EWH", "EWJ", "EWL", "EWQ", "EWU", "EWW"), "2000-01-01"),
    **dict.fromkeys(("EWY", "EWT", "EWZ"), "2002-01-01"),
    **dict.fromkeys(("TLT", "IEF", "LQD"), "2004-01-01"),
    "GLD": "2006-01-01",
}
GROUPS = {
    "US sectors": tuple(f for f in FUNDS if f.startswith("XL")),
    "countries": tuple(f for f in FUNDS if f.startswith("EW")),
    "bonds": ("TLT", "IEF", "LQD"),
    "gold": ("GLD",),
}
RULES = ("K1 weekly close", "K2 sweep of the low", "K3 breakout")
Period = tuple[str, str]
DECISION: Period = ("2000-01-01", "2020-12-31")
SUBPERIODS: tuple[Period, ...] = (
    ("2000-01-01", "2006-12-31"), ("2007-01-01", "2013-12-31"), ("2014-01-01", "2020-12-31")
)  # fmt: skip

SWEEP_DAYS = 20
BREAKOUT_DAYS = 60
HOLD = 10  # trading days from the open of the first to the close of the last
MARGIN = 1e-4  # smallest relative difference that counts, so that rounding never makes a signal
ENOUGH = 0.9  # share of valid days a window needs
COST = 0.002  # buying and selling together
DAILY_LAGS = 2 * HOLD  # Newey-West lags; weekly returns do not overlap and need none
LEVEL = 0.05  # p after Holm must be below it; price_action_sim confirmed it on invented prices before any real data


@dataclass(frozen=True)
class Prices:
    """Daily prices adjusted for splits and dividends. ``valid`` marks the days that may be used."""

    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    valid: pd.DataFrame

    def clean(self, name: str) -> pd.DataFrame:
        return getattr(self, name).where(self.valid)


@dataclass(frozen=True)
class Sample:
    """What a rule would have done: where it is invested and what every possible start would have earned."""

    entries: pd.DataFrame  # True where a trade starts (K1: weeks that are held)
    returns: pd.DataFrame  # return of a trade that starts here, missing where it cannot be measured
    ends: pd.Series  # last day of such a trade
    lags: int
    joined: bool  # neighbouring entries form one position with one cost (K1)


# --- signals, known at the close of their day


def sweep_signal(p: Prices) -> pd.DataFrame:
    """K2: the low is below the lowest of the 20 days before, the close above it and in the upper half of the day."""
    low, close = p.clean("low"), p.clean("close")
    before = low.rolling(SWEEP_DAYS, min_periods=math.ceil(ENOUGH * SWEEP_DAYS)).min().shift(1)
    middle = (p.clean("high") + low) / 2
    up = 1 + MARGIN
    return (low < before * (1 - MARGIN)) & (close > before * up) & (close > middle * up)


def breakout_signal(p: Prices) -> pd.DataFrame:
    """K3: the close is above the highest price of the 60 days before."""
    before = p.clean("high").rolling(BREAKOUT_DAYS, min_periods=math.ceil(ENOUGH * BREAKOUT_DAYS)).max().shift(1)
    return p.clean("close") > before * (1 + MARGIN)


def weeks(calendar: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """Positions of the first and the last trading day of every calendar week."""
    monday = calendar.normalize() - pd.to_timedelta(calendar.day_of_week, unit="D")
    first = np.flatnonzero(np.r_[True, monday[1:] != monday[:-1]])
    return first, np.r_[first[1:] - 1, len(calendar) - 1]


def weekly_signal(p: Prices) -> pd.DataFrame:
    """K1: the last close of the week is above the first open of the week before. One row per week."""
    first, last = weeks(p.close.index)
    opened = p.clean("open").iloc[first].to_numpy()
    closed = p.clean("close").iloc[last].to_numpy()
    signal = np.zeros(closed.shape, dtype=bool)
    signal[1:] = closed[1:] > opened[:-1] * (1 + MARGIN)
    return pd.DataFrame(signal, index=p.close.index[first], columns=p.close.columns)


# --- trades


def _started(index: pd.DatetimeIndex, columns: Iterable[str], starts: dict[str, str]) -> np.ndarray:
    return np.column_stack([index >= pd.Timestamp(starts[c]) for c in columns])


def without_overlap(entries: np.ndarray, hold: int = HOLD) -> np.ndarray:
    """Leave out entries that come while a trade in the same fund is still open."""
    kept = np.zeros_like(entries)
    for column in range(entries.shape[1]):
        free = 0
        for day in np.flatnonzero(entries[:, column]):
            if day >= free:
                kept[day, column] = True
                free = day + hold
    return kept


def daily_sample(p: Prices, signal: pd.DataFrame, starts: dict[str, str], at_close: bool = False) -> Sample:
    """K2 and K3: in at the open after the signal, out at the close of the tenth day. One row per day of entry."""
    index, columns = p.close.index, p.close.columns
    started = _started(index, columns, starts)
    entry = p.clean("close" if at_close else "open")
    returns = p.clean("close").shift(1 - HOLD) / entry - 1
    entries = signal.shift(1, fill_value=False).to_numpy(dtype=bool) & started & entry.notna().to_numpy()
    ends = pd.Series(index, index=index).shift(1 - HOLD)
    return Sample(
        pd.DataFrame(without_overlap(entries), index, columns), returns.where(started), ends, DAILY_LAGS, joined=False
    )


def weekly_sample(p: Prices, signal: pd.DataFrame, starts: dict[str, str], at_close: bool = False) -> Sample:
    """K1: from the first open of the week after the signal to the first open of the week after that."""
    first, _ = weeks(p.close.index)
    index, columns = p.close.index[first], p.close.columns
    started = _started(index, columns, starts)
    price = p.clean("close" if at_close else "open").iloc[first]
    returns = price.shift(-1) / price - 1
    entries = signal.shift(1, fill_value=False).astype(bool) & started
    return Sample(entries, returns.where(started), pd.Series(index, index=index).shift(-1), 0, joined=True)


def samples(
    p: Prices, starts: dict[str, str] = FUNDS, at_close: bool = False, seen: Prices | None = None
) -> dict[str, Sample]:
    """The three rules. ``seen`` gives other prices for the signals only, such as those on a chart."""
    s = seen or p
    return {
        RULES[0]: weekly_sample(p, weekly_signal(s), starts, at_close),
        RULES[1]: daily_sample(p, sweep_signal(s), starts, at_close),
        RULES[2]: daily_sample(p, breakout_signal(s), starts, at_close),
    }


# --- excess return and the shift test


def shifted_statistics(
    entries: np.ndarray, excess: np.ndarray, lags: int, shifts: Sequence[int]
) -> tuple[np.ndarray, np.ndarray]:
    """Mean excess return and its standard error after moving all entries by each number of rows, end to start.

    ``excess`` has a mean of zero for each fund and is missing where no trade can be measured; an entry that lands
    there does not count. The standard error adds up the funds of each row first, so funds that move together are not
    counted as independent (Driscoll and Kraay, 1998), and allows for overlapping trades with Newey-West weights. It
    contains the error of the trades and that of the ordinary days they are compared with. Without the second part a
    rule that comes on calm days, such as K1, gets too small an error and too many false alarms.
    """
    rows, funds = entries.shape
    at, fund = np.nonzero(entries)
    known = np.isfinite(excess)
    filled = np.where(known, excess, 0.0)
    flat, counted = filled.ravel(), known.ravel().astype(float)
    days = np.maximum(known.sum(axis=0), 1)
    means, errors = np.full(len(shifts), np.nan), np.full(len(shifts), np.nan)
    chunk = max(1, 2_000_000 // max(len(at), rows))
    for begin in range(0, len(shifts), chunk):
        k = np.asarray(shifts[begin : begin + chunk])[:, None]
        cell = (at + k) % rows
        line = (cell + rows * np.arange(len(k))[:, None]).ravel()
        cell = cell * funds + fund
        weight = counted[cell]
        n = weight.sum(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = (flat[cell]).sum(axis=1, keepdims=True) / n
            rest = np.nan_to_num(flat[cell] - mean * weight)
            by_row = np.bincount(line, rest.ravel(), rows * len(k)).reshape(len(k), rows)
            own = (fund + funds * np.arange(len(k))[:, None]).ravel()
            share = np.bincount(own, weight.ravel(), funds * len(k)).reshape(len(k), funds) / days
            by_row -= share @ filled.T
            # the sum of all products with Newey-West weights is the mean square of moving sums
            total = np.cumsum(np.pad(by_row, ((0, 0), (lags + 1, lags))), axis=1)
            moving = total[:, lags + 1 :] - total[:, : -lags - 1]
            error = np.sqrt((moving**2).sum(axis=1, keepdims=True) / (lags + 1)) / n
        means[begin : begin + chunk], errors[begin : begin + chunk] = mean[:, 0], error[:, 0]
    return means, errors


@dataclass(frozen=True)
class Estimate:
    """One rule in one period. Returns are fractions per trade (K1: per week held)."""

    n: int
    positions: int
    gross: float  # mean return above that of ordinary days (K1: weeks) of the same fund
    cost: float  # mean cost per trade or week
    error: float  # standard error of gross
    shifted: np.ndarray  # sorted sizes of the t statistic after every shift, without costs
    against_rest: float  # mean of weeks with a signal less that of weeks without
    per_year: float = math.nan  # trades (K1: weeks held) of one fund in one year

    @property
    def net(self) -> float:
        return self.gross - self.cost

    def p(self, value: float) -> float:
        """Two-sided p-value of ``value``: how often a shift gives a t statistic of at least this size."""
        size = abs(value) / self.error
        larger = len(self.shifted) - np.searchsorted(self.shifted, size * (1 - 1e-12), side="left")
        return float((1 + larger) / (1 + len(self.shifted)))

    @property
    def p_yes(self) -> float:
        """With costs in the real result only; 1 without a gain, so that costs alone never look like a finding."""
        return self.p(self.net) if self.net > 0 else 1.0

    @property
    def p_gross(self) -> float:
        return self.p(self.gross)

    @property
    def half_width(self) -> float:
        """Half of the 95% interval: every value inside has p of at least 0.05."""
        count = len(self.shifted)
        rank = math.ceil(0.95 * (count + 1))
        return float(self.shifted[rank - 1] * self.error) if rank <= count else math.inf

    @property
    def break_even(self) -> float:
        """The cost of buying and selling at which nothing is left."""
        return self.gross * self.n / self.positions


def _inside(sample: Sample, periods: Iterable[Period]) -> tuple[np.ndarray, np.ndarray]:
    """Rows of the periods, and those of them whose trades also end in the same period."""
    index = sample.entries.index
    rows, whole = np.zeros(len(index), dtype=bool), np.zeros(len(index), dtype=bool)
    for start, end in periods:
        part = (index >= pd.Timestamp(start)) & (index <= pd.Timestamp(end))
        rows |= part
        whole |= part & (sample.ends <= pd.Timestamp(end)).to_numpy()
    return rows, whole


def excess_returns(sample: Sample, periods: Iterable[Period]) -> tuple[np.ndarray, np.ndarray]:
    """Entries in the periods, and returns less the mean of all returns of the same fund in these periods."""
    rows, whole = _inside(sample, periods)
    returns = sample.returns.to_numpy(dtype=float)[rows].copy()
    returns[~whole[rows]] = np.nan
    count = np.isfinite(returns).sum(axis=0)
    ordinary = np.nansum(returns, axis=0) / np.maximum(count, 1)
    return sample.entries.to_numpy()[rows], returns - ordinary


def count_positions(entries: np.ndarray, excess: np.ndarray, joined: bool) -> int:
    """How often the full cost is paid. Weeks in a row are one position; a week without a price ends it."""
    held = entries & np.isfinite(excess)
    if not joined:
        return int(held.sum())
    return int((held & ~np.vstack([np.zeros((1, held.shape[1]), dtype=bool), held[:-1]])).sum())


def net_excess(sample: Sample, periods: Iterable[Period], cost: float = COST) -> float:
    """Mean excess return after costs, without a test."""
    entries, excess = excess_returns(sample, periods)
    held = entries & np.isfinite(excess)
    if not held.any():
        return float("nan")
    return float(excess[held].mean() - cost * count_positions(entries, excess, sample.joined) / held.sum())


def estimate(
    sample: Sample, period: Period, cost: float = COST, shifts: Callable[[int], Sequence[int]] | None = None
) -> Estimate | None:
    """The rule in one period, with every possible shift inside it. None without a trade."""
    entries, excess = excess_returns(sample, [period])
    held = entries & np.isfinite(excess)
    n = int(held.sum())
    if not n:
        return None
    rows = len(entries)
    wanted = range(1, rows) if shifts is None else shifts(rows)
    means, errors = shifted_statistics(entries, excess, sample.lags, [0, *wanted])
    with np.errstate(invalid="ignore", divide="ignore"):
        shifted = np.abs(means[1:] / errors[1:])
    positions = count_positions(entries, excess, sample.joined)
    others = excess[np.isfinite(excess) & ~entries]
    years = np.isfinite(excess).sum() / (52 if sample.joined else 252)
    return Estimate(
        n, positions, float(means[0]), cost * positions / n, float(errors[0]), np.sort(shifted[np.isfinite(shifted)]),
        float(means[0] - others.mean()) if len(others) else float("nan"), n / years,
    )  # fmt: skip


# --- the decision


@dataclass(frozen=True)
class Verdict:
    answer: str  # "yes", "no evidence" or "negative"
    p_yes: float  # after Holm
    p_gross: float  # after Holm
    without: tuple[float, ...]  # result after costs without each subperiod in turn


def decide(all_samples: dict[str, Sample], main: dict[str, Estimate], level: float | None = None) -> dict[str, Verdict]:
    """Yes needs a gain after costs, p below the level after Holm, and a gain without any one subperiod.

    "Negative" needs a loss before costs with its own Holm-corrected p below the level.
    """
    level = LEVEL if level is None else level
    p_yes = holm({name: e.p_yes for name, e in main.items()})
    p_gross = holm({name: e.p_gross for name, e in main.items()})
    out = {}
    for name, e in main.items():
        without = tuple(net_excess(all_samples[name], [s for s in SUBPERIODS if s != left]) for left in SUBPERIODS)
        answer = "no evidence"
        if e.net > 0 and p_yes[name] < level and all(w > 0 for w in without):
            answer = "yes"
        elif e.gross < 0 and p_gross[name] < level:
            answer = "negative"
        out[name] = Verdict(answer, p_yes[name], p_gross[name], without)
    return out
