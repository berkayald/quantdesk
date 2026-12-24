"""Comparing volatility forecasts: QLIKE, the Diebold-Mariano test and Holm's correction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import t as student_t


def qlike(outcome, forecast):
    """QLIKE loss of variance forecasts: zero for a perfect one, and worse for too low than for too high.

    It ranks forecasts correctly even when the outcome is only a noisy measure of the variance (Patton, 2011).
    """
    ratio = np.asarray(outcome, dtype=float) / np.asarray(forecast, dtype=float)
    return ratio - np.log(ratio) - 1


def long_run_variance(x: np.ndarray, lags: int) -> float:
    """Newey-West (1987) variance of sqrt(n) times the mean of x."""
    e = np.asarray(x, dtype=float) - np.mean(x)
    n = len(e)
    total = e @ e
    for k in range(1, min(lags, n - 1) + 1):
        total += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k])
    return float(total / n)


@dataclass(frozen=True)
class Comparison:
    """The mean loss difference; positive when the challenger is better."""

    gain: float
    t: float
    p: float  # two-sided
    n: int


def diebold_mariano(benchmark_loss, challenger_loss, horizon: int, lags: int) -> Comparison:
    """Diebold-Mariano (1995) test of equal expected loss for forecasts ``horizon`` days ahead.

    Overlapping targets make the loss differences of neighbouring days alike, so the variance is Newey-West.
    The t statistic has the small-sample factor of Harvey, Leybourne and Newbold (1997).
    """
    d = np.asarray(benchmark_loss, dtype=float) - np.asarray(challenger_loss, dtype=float)
    n = len(d)
    if n <= 2 * horizon:
        raise ValueError(f"{n} forecasts are too few for a horizon of {horizon} days")
    variance = long_run_variance(d, lags)
    gain = float(d.mean())
    if variance <= 0:
        raise ValueError("the loss differences do not vary")
    factor = np.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
    stat = float(factor * gain / np.sqrt(variance / n))
    return Comparison(gain, stat, float(2 * student_t.sf(abs(stat), n - 1)), n)


def holm(p_values: dict[str, float]) -> dict[str, float]:
    """Holm's (1979) p-values: the chance of any false alarm in the whole family stays at the level."""
    out, worst = {}, 0.0
    for i, (name, p) in enumerate(sorted(p_values.items(), key=lambda item: item[1])):
        worst = max(worst, min(1.0, (len(p_values) - i) * p))
        out[name] = worst
    return out
