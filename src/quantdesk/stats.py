"""Statistical tests: is there anything predictable in the returns?"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm


def ljung_box_p(returns: pd.Series, lags: int = 10) -> float:
    """p-value of the Ljung-Box test for autocorrelation up to ``lags``."""
    from statsmodels.stats.diagnostic import acorr_ljungbox

    return float(acorr_ljungbox(returns, lags=[lags], return_df=True)["lb_pvalue"].iloc[0])


def variance_ratio(returns: pd.Series, q: int) -> tuple[float, float]:
    """Lo-MacKinlay (1988) variance ratio with the heteroskedasticity-robust z statistic.

    VR > 1 hints at momentum, VR < 1 at mean reversion, VR = 1 is a random walk.
    Returns ``(VR, two-sided p-value)``.
    """
    x = np.asarray(returns, dtype=float)
    n, mu = len(x), x.mean()
    s1 = ((x - mu) ** 2).sum() / (n - 1)
    xq = pd.Series(x).rolling(q).sum().dropna().to_numpy()
    sq = ((xq - q * mu) ** 2).sum() / (q * (n - q + 1) * (1 - q / n))
    vr = sq / s1
    e = (x - mu) ** 2
    theta = sum(
        (2 * (q - j) / q) ** 2 * (e[j:] * e[:-j]).sum() / e.sum() ** 2 * n for j in range(1, q)
    )
    z = np.sqrt(n) * (vr - 1) / np.sqrt(theta)  # theta is the variance of sqrt(n) * (VR - 1)
    return float(vr), float(2 * (1 - norm.cdf(abs(z))))


def event_study(close: pd.Series, events: pd.Series, horizon: int) -> dict[str, float]:
    """Average forward log return after event days versus the same event pattern at other times.

    ``events`` is a boolean Series on the same index. Forward returns of neighbouring days share
    most of their days, so clustered events carry less information than their number suggests.
    The p-values therefore come from a circular-shift test: the whole event pattern is moved to
    every other starting day, which keeps both the clusters and the overlap. They are one-sided,
    and the smallest possible value is 1 / (number of days with a forward return).
    """
    fwd = np.log(close.shift(-horizon) / close)
    valid = fwd.notna()
    allf = fwd[valid].to_numpy()
    is_event = events.reindex(fwd.index, fill_value=False)[valid].to_numpy(dtype=bool)
    ev = allf[is_event]
    if len(ev) == 0:
        return {"n": 0, "mean": np.nan, "hit_rate": np.nan, "p_lower": np.nan, "p_higher": np.nan}
    days = np.flatnonzero(is_event)
    shifted = np.array([allf[(days + s) % len(allf)].mean() for s in range(len(allf))])
    m = float(ev.mean())
    tol = 1e-12  # shifts that pick the same days must count as ties despite rounding
    return {
        "n": int(len(ev)),
        "mean": m,
        "hit_rate": float((ev > 0).mean()),
        "p_lower": float((shifted <= m + tol).mean()),
        "p_higher": float((shifted >= m - tol).mean()),
    }
