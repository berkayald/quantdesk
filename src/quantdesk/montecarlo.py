"""Monte Carlo price paths: GBM, stationary block bootstrap and GARCH-t.

All simulators return an array of shape ``(n_paths, horizon)`` of prices, one column per
trading day after today. By default the paths are martingales (no drift): they measure
risk and dispersion, not direction. Pass ``annual_drift`` to test a view.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .volatility import TRADING_DAYS, GarchFit


def _to_prices(s0: float, log_ret: np.ndarray, annual_drift: float) -> np.ndarray:
    # martingale correction per step, then add the requested drift
    log_ret = log_ret - np.log(np.mean(np.exp(log_ret), axis=0))
    log_ret = log_ret + annual_drift / TRADING_DAYS
    return s0 * np.exp(np.cumsum(log_ret, axis=1))


def gbm(s0, sigma, horizon, n=20000, annual_drift=0.0, seed=0) -> np.ndarray:
    """Geometric Brownian motion with constant annual volatility ``sigma``."""
    rng = np.random.default_rng(seed)
    sd = sigma / np.sqrt(TRADING_DAYS)
    lr = rng.standard_normal((n, horizon)) * sd
    return _to_prices(s0, lr, annual_drift)


def block_bootstrap(
    returns: pd.Series, s0, horizon, n=20000, mean_block=10, annual_drift=0.0, seed=0
) -> np.ndarray:
    """Stationary bootstrap (Politis & Romano, 1994) of historical daily log returns.

    Blocks of random length (mean ``mean_block``) keep fat tails and volatility clustering.
    """
    rng = np.random.default_rng(seed)
    r = (returns - returns.mean()).to_numpy()
    m = len(r)
    idx = np.empty((n, horizon), dtype=int)
    idx[:, 0] = rng.integers(0, m, n)
    new_block = rng.random((n, horizon)) < 1 / mean_block
    jump = rng.integers(0, m, (n, horizon))
    for t in range(1, horizon):
        idx[:, t] = np.where(new_block[:, t], jump[:, t], (idx[:, t - 1] + 1) % m)
    return _to_prices(s0, r[idx], annual_drift)


def garch_t(
    fit: GarchFit, s0, horizon, n=20000, vol_cap=2.0, annual_drift=0.0, seed=0
) -> np.ndarray:
    """Simulate from a fitted GARCH(1,1)-t, starting at today's conditional variance.

    ``vol_cap`` caps the annualized conditional volatility so near-integrated fits
    cannot explode.
    """
    rng = np.random.default_rng(seed)
    cap = (vol_cap * 100 / np.sqrt(TRADING_DAYS)) ** 2
    h = np.full(n, fit.last_variance)
    z = rng.standard_t(fit.nu, (n, horizon)) * np.sqrt((fit.nu - 2) / fit.nu)
    lr = np.empty((n, horizon))
    for t in range(horizon):
        e = np.sqrt(h) * z[:, t]
        lr[:, t] = e / 100
        h = np.minimum(fit.omega + fit.alpha * e**2 + fit.beta * h, cap)
    return _to_prices(s0, lr, annual_drift)


def summarize(paths: np.ndarray, s0: float, days: int, levels: list[float] | None = None) -> dict:
    """Distribution at day ``days`` plus touch probabilities for price ``levels``.

    A level counts as touched when a daily close reaches it. The paths have no prices within the
    day, so the probability of trading at the level at any moment is higher.
    """
    p = paths[:, :days]
    end = p[:, -1]
    out = {
        "q05": float(np.percentile(end, 5)),
        "q25": float(np.percentile(end, 25)),
        "median": float(np.median(end)),
        "q75": float(np.percentile(end, 75)),
        "q95": float(np.percentile(end, 95)),
        "p_up": float((end > s0).mean()),
    }
    for lv in levels or []:
        key = f"touch_{lv:g}"
        out[key] = float((p.max(axis=1) >= lv).mean() if lv >= s0 else (p.min(axis=1) <= lv).mean())
    return out
