"""Forecasting the S&P 500 variance of the next 21 trading days, one day at a time, without look-ahead.

The five models, the data rules and the walk-forward scheme were fixed before the test was run on real
data; ``docs/FORECAST_TEST.md`` explains each choice. All variances are annualized, as decimals squared.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .volatility import TRADING_DAYS, fit_garch

HORIZON = 21  # trading days in the target, in the embargo and between two refits
FIRST_FORECAST = "2000-01-01"
MODELS = ("raw VIX", "adjusted VIX", "HAR", "GARCH", "HAR+VIX")
HAR_TERMS = ("day", "week", "month")
RANGE_CARRY = 5  # the daily range may be at most this many days old
WEEK, WEEK_MIN = 5, 4  # days in the average, valid days it needs
MONTH, MONTH_MIN = 21, 15


@dataclass
class Panel:
    """One row per trading day: what is known at its close, and the variance of the 21 days after it."""

    rows: pd.DataFrame  # ret, day, week, month, vix2, target
    issues: dict[str, list[pd.Timestamp]] = field(default_factory=dict)  # data rule -> days it applied to


def next_variance(returns: pd.Series, horizon: int = HORIZON) -> pd.Series:
    """Annualized variance of the ``horizon`` returns after each day, with a mean of zero.

    Missing for the last ``horizon`` days. Each window is summed on its own: a running sum would leave
    rounding noise in a window that is exactly zero.
    """
    out = np.full(len(returns), np.nan)
    if len(returns) > horizon:
        windows = np.lib.stride_tricks.sliding_window_view(returns.to_numpy(dtype=float) ** 2, horizon)
        out[:-horizon] = windows[1:].sum(axis=1) * TRADING_DAYS / horizon
    return pd.Series(out, index=returns.index)


def build_panel(prices: pd.DataFrame, vix: pd.Series, vix_lag: int = 0) -> Panel:
    """Apply the data rules and build the model inputs.

    ``prices`` has the columns high, low and close. ``vix`` is the closing index in points; ``vix_lag=1``
    uses the close of the day before, because the VIX closes 15 minutes after the stock market.
    """
    for name, index in (("prices", prices.index), ("vix", vix.index)):
        if not (index.is_monotonic_increasing and index.is_unique):
            raise ValueError(f"{name}: dates must be sorted and unique")
    priced = prices["close"] > 0
    vix = vix.where(vix > 0)
    p = prices[priced]
    ok = (p["low"] > 0) & (p["high"] > p["low"])
    ok &= p["close"].between(p["low"] * (1 - 1e-6), p["high"] * (1 + 1e-6))
    ranges = np.log(p["high"].where(ok) / p["low"].where(ok)) ** 2 / (4 * np.log(2)) * TRADING_DAYS
    ret = np.log(p["close"]).diff()
    vix_day = vix.reindex(p.index)
    target = next_variance(ret)
    rows = pd.DataFrame(
        {
            "ret": ret,
            "day": ranges.ffill(limit=RANGE_CARRY),
            "week": ranges.rolling(WEEK, min_periods=WEEK_MIN).mean(),
            "month": ranges.rolling(MONTH, min_periods=MONTH_MIN).mean(),
            "vix2": (vix_day.shift(vix_lag) / 100) ** 2,
            "target": target.where(target > 0),
        }
    )
    known = vix.dropna().index
    inside = known[(known >= p.index[0]) & (known <= p.index[-1])] if len(p) else known[:0]
    issues = {
        "daily range missing, zero or inconsistent": list(p.index[~ok]),
        "S&P 500 close missing on a day with a VIX": list(inside.difference(p.index)),
        "VIX missing on a day with an S&P 500 close": list(p.index[vix_day.isna()]),
        "variance of the next 21 days is zero": list(p.index[target == 0]),
    }
    return Panel(rows, issues)


def log_model(x: np.ndarray, y: np.ndarray, start: int, horizon: int = HORIZON) -> np.ndarray:
    """Walk-forward forecasts of y from a regression of ln(y) on x, refitted every ``horizon`` days.

    ``x`` includes the constant. Day ``t`` is trained on rows up to ``t - horizon`` at the latest, whose
    outcome is complete on day ``t``. Rows with a missing value are skipped. The forecast is turned back
    from logs with the average exponential of the training errors (Duan, 1983).
    """
    usable = np.isfinite(x).all(axis=1) & np.isfinite(y) & (y > 0)
    complete = np.cumsum(usable)  # number of usable rows up to each day
    rows, log_y = x[usable], np.log(y[usable])
    out = np.full(len(y), np.nan)
    for s in range(start, len(y), horizon):
        train = int(complete[s - horizon]) if s >= horizon else 0
        if train <= 2 * x.shape[1]:
            raise ValueError(f"only {train} training rows before the first forecast")
        a, b = rows[:train], log_y[:train]
        coef = np.linalg.solve(a.T @ a, a.T @ b)
        smear = np.exp(b - a @ coef).mean()
        out[s : s + horizon] = np.exp(x[s : s + horizon] @ coef) * smear
    return out


def garch_forecasts(returns: pd.Series, start: int, horizon: int = HORIZON) -> tuple[np.ndarray, int]:
    """Walk-forward GARCH(1,1)-t forecasts of the average variance of the next ``horizon`` days.

    The parameters come from all returns up to the refit day and stay fixed for ``horizon`` days, while the
    variance is updated with every new return. Also returns the number of fits that did not converge.
    """
    r = returns.to_numpy(dtype=float)
    first = int(np.flatnonzero(np.isfinite(r))[0])
    out, failed = np.full(len(r), np.nan), 0
    for s in range(start, len(r), horizon):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit = fit_garch(returns.iloc[first : s + 1])
        failed += any("onverge" in str(w.message) for w in caught)
        for t in range(s, min(s + horizon, len(r))):
            if t > s:
                fit.last_variance = fit.omega + fit.alpha * (r[t] * 100) ** 2 + fit.beta * fit.last_variance
            out[t] = fit.forecast_variance(horizon).mean() / 1e4 * TRADING_DAYS
    return out, failed


def design(rows: pd.DataFrame, columns: tuple[str, ...]) -> np.ndarray:
    """A constant and the logs of the columns."""
    return np.column_stack([np.ones(len(rows)), np.log(rows[list(columns)].to_numpy(dtype=float))])


def training_target(rows: pd.DataFrame) -> np.ndarray:
    """The outcome, missing on days that lack an input of any model, so that all are trained on the same days."""
    complete = rows[[*HAR_TERMS, "vix2"]].notna().all(axis=1)
    return rows["target"].where(complete).to_numpy()


def walk_forward(panel: Panel, first: str = FIRST_FORECAST, garch: bool = True) -> tuple[pd.DataFrame, int]:
    """Daily forecasts of the models from ``first`` on, the outcome, and the number of failed GARCH fits.

    A day is kept only if every model has a forecast, so all are judged on the same days. The outcome is
    missing while its 21 days are not over.
    """
    rows = panel.rows
    start = int(rows.index.searchsorted(pd.Timestamp(first)))
    if start >= len(rows):
        raise ValueError(f"no prices from {first} on")
    y = training_target(rows)
    out = pd.DataFrame({"raw VIX": rows["vix2"]}, index=rows.index)
    out["adjusted VIX"] = log_model(design(rows, ("vix2",)), y, start)
    out["HAR"] = log_model(design(rows, HAR_TERMS), y, start)
    failed = 0
    if garch:
        out["GARCH"], failed = garch_forecasts(rows["ret"], start)
    out["HAR+VIX"] = log_model(design(rows, (*HAR_TERMS, "vix2")), y, start)
    return out.iloc[start:].dropna().assign(outcome=rows["target"]), failed
