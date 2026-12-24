import numpy as np
import pandas as pd
import pytest
from arch.unitroot import VarianceRatio
from scipy.stats import chi2

from quantdesk import indicators, stats, volatility


def test_rsi_bounds(prices):
    r = indicators.rsi(prices["close"]).dropna()
    assert ((r >= 0) & (r <= 100)).all()


def test_volume_profile_sums_to_one(prices):
    assert indicators.volume_profile(prices).sum() == np.float64(1.0) or abs(
        indicators.volume_profile(prices).sum() - 1
    ) < 1e-9


def test_snapshot_keys(prices):
    s = indicators.snapshot(prices)
    for k in ("rsi14", "cmf20", "atr14", "vwap_all"):
        assert np.isfinite(s[k])


def test_random_walk_not_rejected(prices):
    r = volatility.log_returns(prices["close"])
    vr, p = stats.variance_ratio(r, 5)
    assert 0.5 < vr < 1.5 and 0 <= p <= 1
    assert 0 <= stats.ljung_box_p(r) <= 1


def test_event_study(prices):
    c = prices["close"]
    ev = np.log(c).diff() > 0.03
    res = stats.event_study(c, ev, horizon=5)
    assert res["n"] >= 1 and 0 <= res["p_lower"] <= 1


def ar1(phi: float, rng: np.random.Generator, n: int = 500, burn: int = 100) -> np.ndarray:
    """Returns with autocorrelation ``phi``; ``phi = 0`` makes the price a random walk."""
    x = rng.normal(0, 0.02, n + burn)
    for t in range(1, len(x)):
        x[t] += phi * x[t - 1]
    return x[burn:]


def rejection_rate(phi: float, q: int, sims: int = 1000) -> float:
    rng = np.random.default_rng(7)
    return float(np.mean([stats.variance_ratio(ar1(phi, rng), q)[1] < 0.05 for _ in range(sims)]))


@pytest.mark.parametrize("q", [2, 5, 10])
def test_variance_ratio_size(q):
    """A 5% test must reject a true random walk about 5% of the time (3 standard errors = 2.1%)."""
    assert rejection_rate(0.0, q) == pytest.approx(0.05, abs=0.021)


@pytest.mark.parametrize("q, power", [(2, 0.97), (5, 0.88)])
def test_variance_ratio_power(q, power):
    """AR(1) returns with coefficient 0.2 and 500 observations must be detected nearly always."""
    assert rejection_rate(0.2, q, sims=300) > power


@pytest.mark.parametrize("phi", [-0.2, 0.0, 0.1, 0.3])
@pytest.mark.parametrize("q", [2, 5, 10])
def test_variance_ratio_matches_arch_package(phi, q):
    x = ar1(phi, np.random.default_rng(3))
    log_price = np.concatenate([[0.0], np.cumsum(x)])
    ref = VarianceRatio(log_price, q, trend="c", robust=True, debiased=True)
    assert stats.variance_ratio(x, q) == pytest.approx((ref.vr, ref.pvalue), abs=1e-9)


def false_alarms(clustered: bool, sims: int = 400, n: int = 500, horizon: int = 10) -> float:
    """Share of random walks on which the event study is significant at 5% (two-sided)."""
    rng = np.random.default_rng(11)
    hits = 0
    for _ in range(sims):
        close = pd.Series(np.exp(np.cumsum(rng.normal(0, 0.02, n))))
        events = pd.Series(False, close.index)
        if clustered:
            for start in rng.choice(n - 10, 5, replace=False):
                events.iloc[start : start + 10] = True
        else:
            events.iloc[rng.choice(n, 20, replace=False)] = True
        res = stats.event_study(close, events, horizon)
        hits += min(res["p_lower"], res["p_higher"]) < 0.025
    return hits / sims


@pytest.mark.parametrize("clustered", [True, False])
def test_event_study_false_alarm_rate(clustered):
    """Overlapping forward returns of clustered events must not create significance."""
    assert false_alarms(clustered) == pytest.approx(0.05, abs=0.035)


def test_event_study_finds_a_real_effect():
    rng = np.random.default_rng(5)
    r = rng.normal(0, 0.01, 500)
    days = rng.choice(np.arange(5, 490), 20, replace=False)
    r[days + 1] += 0.02
    events = pd.Series(False, range(500))
    events.iloc[days] = True
    res = stats.event_study(pd.Series(np.exp(np.cumsum(r))), events, 1)
    assert res["n"] == 20 and res["p_higher"] < 0.01 and res["p_lower"] > 0.99


def test_rsi_by_hand():
    """n = 2, changes +2, -1, +3: average gain 2, 1, 2 and loss 0, 0.5, 0.25, so RS = 8."""
    assert indicators.rsi(pd.Series([10.0, 12.0, 11.0, 14.0]), n=2).iloc[-1] == pytest.approx(100 - 100 / 9)


def test_cmf_by_hand():
    """Close at the high (+1) on 100 shares, then a quarter up the range (-0.5) on 300 shares."""
    df = pd.DataFrame({"high": [12.0, 12.0], "low": [10.0, 8.0], "close": [12.0, 9.0], "volume": [100.0, 300.0]})
    assert indicators.cmf(df, n=2).iloc[-1] == pytest.approx((100 - 150) / 400)


def test_event_study_mean_by_hand():
    """Event on day 1, horizon 2: the return runs from day 1 to day 3."""
    close = pd.Series([100.0, 110.0, 90.0, 121.0, 80.0])
    res = stats.event_study(close, pd.Series([False, True, False, False, False]), 2)
    assert res["n"] == 1 and res["mean"] == pytest.approx(np.log(1.1))


@pytest.mark.parametrize("lags", [1, 5, 10])
def test_ljung_box_by_hand(lags):
    """Q = n (n + 2) sum of rho_k^2 / (n - k), chi-squared with ``lags`` degrees of freedom."""
    x = ar1(0.1, np.random.default_rng(2), n=300)
    n, d = len(x), x - x.mean()
    rho = [(d[k:] @ d[:-k]) / (d @ d) for k in range(1, lags + 1)]
    q = n * (n + 2) * sum(p**2 / (n - k) for k, p in enumerate(rho, 1))
    assert stats.ljung_box_p(pd.Series(x), lags) == pytest.approx(chi2.sf(q, lags))


def test_event_study_hit_rate_and_direction():
    """Three events with next-day returns +, +, -; mirrored prices must swap the two p-values."""
    r = np.array([0, 0.03, -0.01, 0.02, 0.01, -0.02, 0.0, 0.01, -0.01, 0.005])
    close = pd.Series(np.exp(np.cumsum(r)))
    events = pd.Series([True, False, True, False, True, False, False, False, False, False])
    up, down = stats.event_study(close, events, 1), stats.event_study(1 / close, events, 1)
    assert up["hit_rate"] == pytest.approx(2 / 3) and down["hit_rate"] == pytest.approx(1 / 3)
    assert up["mean"] == pytest.approx(0.01) and down["mean"] == pytest.approx(-0.01)
    assert up["p_higher"] == pytest.approx(down["p_lower"]) and up["p_higher"] < up["p_lower"]


def test_event_study_without_events():
    res = stats.event_study(pd.Series([1.0, 2.0, 3.0]), pd.Series([False] * 3), 1)
    assert res["n"] == 0 and np.isnan(res["mean"])
