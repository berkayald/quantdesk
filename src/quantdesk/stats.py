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
    z = (vr - 1) / np.sqrt(theta)
    return float(vr), float(2 * (1 - norm.cdf(abs(z))))


def event_study(
    close: pd.Series, events: pd.Series, horizon: int, n_boot: int = 20000, seed: int = 0
) -> dict[str, float]:
    """Average forward log return after event days versus random days.

    ``events`` is a boolean Series on the same index. The p-values compare the event mean
    with the means of ``n_boot`` random samples of the same size (bootstrap).
    """
    fwd = np.log(close.shift(-horizon) / close)
    ev = fwd[events.reindex(fwd.index, fill_value=False)].dropna()
    allf = fwd.dropna().to_numpy()
    if len(ev) == 0:
        return {"n": 0, "mean": np.nan, "hit_rate": np.nan, "p_lower": np.nan, "p_higher": np.nan}
    rng = np.random.default_rng(seed)
    boot = rng.choice(allf, size=(n_boot, len(ev))).mean(axis=1)
    m = float(ev.mean())
    return {
        "n": int(len(ev)),
        "mean": m,
        "hit_rate": float((ev > 0).mean()),
        "p_lower": float((boot <= m).mean()),
        "p_higher": float((boot >= m).mean()),
    }
