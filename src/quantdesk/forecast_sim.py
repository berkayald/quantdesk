"""How often does the main comparison say "yes" when it should not, and what can it detect?

The HAR+VIX model contains the adjusted VIX model. For such nested models the Diebold-Mariano statistic need
not follow the usual distribution, so both models run here on invented histories as long as the real one, with
the same expanding window. Run ``python -m quantdesk.forecast_sim`` to reproduce the numbers in
``docs/FORECAST_TEST.md``. No market data is used.
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from .evaluation import diebold_mariano, qlike
from .forecast import HAR_TERMS, HORIZON, MONTH, WEEK, design, log_model, next_variance, training_target
from .volatility import TRADING_DAYS

LAGS = 42
DAYS, START = 9310, 2527  # about 1990 to 2026, first forecast in 2000
PERSISTENCE = (0.97, 0.98, 0.99)  # of the daily log variance
LOG_VARIANCE_SD = 0.9
LEVEL = 0.16**2 / TRADING_DAYS  # median daily variance
TAIL = 6  # degrees of freedom of the daily return given the variance, a usual value for a stock index
NOISE = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5)  # sd of the noise in ln VIX^2 in the power runs


def unit_days(rng: np.random.Generator, count: int = 100_000, steps: int = 78) -> tuple[np.ndarray, np.ndarray]:
    """Log return and high-low range of days with variance one, from five-minute steps of a random walk."""
    path = np.cumsum(rng.standard_normal((count, steps), dtype=np.float32), axis=1) / np.sqrt(steps)
    return path[:, -1].astype(float), (np.maximum(path.max(1), 0) - np.minimum(path.min(1), 0)).astype(float)


def _ar1(rng: np.random.Generator, n: int, phi: float, sd: float) -> np.ndarray:
    from scipy.signal import lfilter

    shocks = rng.standard_normal(n) * sd * np.sqrt(1 - phi**2)
    shocks[0] = rng.standard_normal() * sd
    return lfilter([1.0], [1.0, -phi], shocks)


def world(rng, days, n: int = DAYS, phi: float = 0.98, noise: float = 0.0) -> pd.DataFrame:
    """One invented history with the columns of a panel.

    The log variance follows an AR(1), so today's level is all there is to know. Without noise the VIX is
    exactly the expected variance of the next 21 days and past prices cannot add anything. With noise (as slow
    as the variance itself, like a changing risk premium) past prices carry information that the VIX lacks.
    """
    x = _ar1(rng, n, phi, LOG_VARIANCE_SD)
    surprise = (TAIL - 2) / rng.chisquare(TAIL, n)  # mean one and new every day: nobody can forecast it
    sd = np.sqrt(LEVEL * np.exp(x) * surprise)
    pick = rng.integers(len(days[0]), size=n)
    ret = pd.Series(sd * days[0][pick])
    ranges = pd.Series((sd * days[1][pick]) ** 2 / (4 * np.log(2)) * TRADING_DAYS)
    step = phi ** np.arange(1, HORIZON + 1)
    ahead = np.exp(np.outer(x, step) + LOG_VARIANCE_SD**2 * (1 - step**2) / 2).mean(axis=1)
    vix2 = LEVEL * TRADING_DAYS * ahead
    if noise:
        vix2 = vix2 * np.exp(_ar1(rng, n, phi, noise))
    return pd.DataFrame(
        {"day": ranges, "week": ranges.rolling(WEEK).mean(), "month": ranges.rolling(MONTH).mean(),
         "vix2": vix2, "target": next_variance(ret)}
    )  # fmt: skip


def one_run(seed: int, phi: float, noise: float, n: int = DAYS, start: int = START) -> tuple[float, float, float]:
    """t statistic, QLIKE gain and the loss of the adjusted VIX in one invented history."""
    rng = np.random.default_rng([seed, round(phi * 1000), round(noise * 1000)])
    rows = world(rng, _DAYS_POOL or _pool(), n, phi, noise)
    y = training_target(rows)
    small = log_model(design(rows, ("vix2",)), y, start)
    large = log_model(design(rows, (*HAR_TERMS, "vix2")), y, start)
    keep = slice(start, n - HORIZON)
    base = qlike(y[keep], small[keep])
    dm = diebold_mariano(base, qlike(y[keep], large[keep]), HORIZON, LAGS)
    return dm.t, dm.gain, float(base.mean())


def cndr_run(seed: int, phi: float, n: int = DAYS - START) -> tuple[bool, bool]:
    """The CNDR regression with a signal that has nothing to do with the returns: p < 0.05, and a false yes."""
    from .forecast_report import _slope, cndr_table, predicts

    rng = np.random.default_rng([seed, round(phi * 1000)])
    days = pd.bdate_range("2000-01-03", periods=n)
    signal = pd.Series(_ar1(rng, n, phi, 0.3), index=days)
    returns = 0.004 * rng.standard_t(4, n) / np.sqrt(2)  # daily standard deviation 0.4%, fat tails
    table = cndr_table(signal, pd.Series(100 * np.cumprod(1 + returns), index=days), signal * 0 + 3, days)
    result = _slope("", table, LAGS)
    return result.p < 0.05, predicts(result)


_DAYS_POOL: list = []


def _pool() -> list:
    _DAYS_POOL.extend(unit_days(np.random.default_rng(0)))
    return _DAYS_POOL


def critical_value(null_t: dict[float, np.ndarray], n: int = DAYS - HORIZON - START) -> float:
    """The rule fixed before the real data: the usual two-sided 5% limit, or the largest simulated 97.5% point.

    It can only make the test stricter, never easier.
    """
    return float(max(student_t.ppf(0.975, n - 1), *(np.quantile(t, 0.975) for t in null_t.values())))


def detectable(gains: list[float], power: list[float], wanted: float = 0.8) -> float:
    """The smallest average gain that is found with the wanted probability, by linear interpolation."""
    for i, share in enumerate(power):
        if share >= wanted:
            if i == 0:
                return gains[0]
            weight = (wanted - power[i - 1]) / (share - power[i - 1])
            return gains[i - 1] + weight * (gains[i] - gains[i - 1])
    return float("nan")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m quantdesk.forecast_sim", description=__doc__.splitlines()[0])
    p.add_argument("--runs", type=int, default=2000, help="histories per case")
    p.add_argument("--power-runs", type=int, default=500, help="histories per case for the power")
    p.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    p.add_argument("--part", choices=("forecast", "cndr", "all"), default="all", help="which question to simulate")
    a = p.parse_args(argv)
    if a.part != "forecast":
        print("CNDR regression with an unrelated signal")
        print("persistence  p < 0.05  false yes")
        with ProcessPoolExecutor(a.jobs) as workers:
            for phi in PERSISTENCE:
                r = np.array(list(workers.map(partial(cndr_run, phi=phi), range(a.runs), chunksize=20)))
                print(f"{phi:<11}  {r[:, 0].mean():>8.1%}  {r[:, 1].mean():>9.1%}", flush=True)
    if a.part == "cndr":
        return 0
    with ProcessPoolExecutor(a.jobs) as workers:

        def repeat(phi: float, noise: float, runs: int) -> np.ndarray:
            return np.array(list(workers.map(partial(one_run, phi=phi, noise=noise), range(runs), chunksize=20)))

        null = {phi: repeat(phi, 0.0, a.runs) for phi in PERSISTENCE}
        limit = critical_value({phi: r[:, 0] for phi, r in null.items()})
        usual = student_t.ppf(0.975, DAYS)
        print("Only the VIX carries information")
        print("persistence  97.5% point of t  yes at the usual limit  mean gain  QLIKE of adjusted VIX")
        for phi, r in null.items():
            print(f"{phi:<11}  {np.quantile(r[:, 0], 0.975):>16.2f}  {(r[:, 0] > usual).mean():>22.2%}  "
                  f"{r[:, 1].mean():>9.5f}  {r[:, 2].mean():>21.3f}", flush=True)  # fmt: skip
        print(f"critical value: {limit:.4f}")
        print("Past prices carry information too")
        print("persistence  noise in ln VIX^2  mean gain  gain in %  yes")
        for phi in PERSISTENCE:
            gains, relative, power = [], [], []
            for noise in NOISE:
                r = repeat(phi, noise, a.power_runs)
                gains.append(r[:, 1].mean())
                relative.append(r[:, 1].mean() / r[:, 2].mean())
                power.append((r[:, 0] > limit).mean())
                print(f"{phi:<11}  {noise:>16}  {gains[-1]:>9.5f}  {relative[-1]:>9.2%}  {power[-1]:>5.1%}", flush=True)
            print(f"{phi}: found with 80% probability: gain {detectable(gains, power):.5f}, "
                  f"{detectable(relative, power):.2%} of the adjusted VIX loss", flush=True)  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
