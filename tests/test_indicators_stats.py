import numpy as np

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
    res = stats.event_study(c, ev, horizon=5, n_boot=2000)
    assert res["n"] >= 1 and 0 <= res["p_lower"] <= 1
