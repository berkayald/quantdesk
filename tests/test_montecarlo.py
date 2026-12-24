import numpy as np
import pandas as pd
import pytest

from quantdesk import montecarlo, volatility


def test_bootstrap_is_martingale(prices):
    r = volatility.log_returns(prices["close"])
    p = montecarlo.block_bootstrap(r, 100.0, 20, n=40000, seed=1)
    assert p.shape == (40000, 20)
    assert p[:, -1].mean() == pytest.approx(100.0, rel=0.01)


def test_gbm_volatility():
    p = montecarlo.gbm(100.0, 0.4, 252, n=20000, seed=2)
    lr = np.diff(np.log(p), axis=1)
    assert lr.std() * np.sqrt(252) == pytest.approx(0.4, rel=0.02)


def test_garch_paths_and_summary(prices):
    fit = volatility.fit_garch(volatility.log_returns(prices["close"]))
    p = montecarlo.garch_t(fit, 50.0, 30, n=5000, seed=3)
    s = montecarlo.summarize(p, 50.0, 21, [55.0, 45.0])
    assert s["q05"] < s["median"] < s["q95"]
    assert 0 <= s["touch_55"] <= 1 and 0 <= s["touch_45"] <= 1


@pytest.mark.parametrize("drift", [0.0, 0.3, -0.3])
def test_mean_price_follows_the_drift(drift):
    """E[S_T] = S_0 exp(mu T); without the martingale correction it would be 13% higher at 50% volatility."""
    p = montecarlo.gbm(100.0, 0.5, 252, n=40000, annual_drift=drift, seed=4)
    assert p[:, -1].mean() == pytest.approx(100 * np.exp(drift), rel=0.012)  # 4 standard errors


def test_garch_first_day_has_the_requested_variance():
    """Student-t shocks must be scaled to unit variance: a daily variance of 4 is a 2% move."""
    fit = volatility.GarchFit(omega=0.05, alpha=0.1, beta=0.8, nu=6, last_variance=4.0, last_return=0.0)
    p = montecarlo.garch_t(fit, 1.0, 1, n=200000, seed=5)
    assert np.log(p[:, 0]).std() == pytest.approx(0.02, rel=0.015)


def test_garch_reacts_to_shocks_with_alpha():
    """Var_t(r_{t+1}) = omega + alpha r_t^2 + beta h_t, so r_2^2 regressed on r_1^2 has slope alpha."""
    fit = volatility.GarchFit(omega=0.05, alpha=0.1, beta=0.8, nu=100, last_variance=1.0, last_return=0.0)
    lr = np.diff(np.log(montecarlo.garch_t(fit, 1.0, 2, n=400000, seed=6)), axis=1, prepend=0.0) * 100
    x, y = lr[:, 0] ** 2, lr[:, 1] ** 2
    slope = np.cov(x, y)[0, 1] / x.var()
    assert slope == pytest.approx(0.1, abs=0.01)
    assert y.mean() == pytest.approx(0.05 + 0.1 + 0.8, rel=0.02)


def test_bootstrap_keeps_blocks():
    """The stationary bootstrap scales the lag-k autocorrelation by (1 - 1/mean_block)^k.

    An alternating series has autocorrelations -1 and +1, so blocks of mean 10 give -0.9 and 0.81.
    """
    alternating = pd.Series(np.tile([0.01, -0.01], 100))
    p = montecarlo.block_bootstrap(alternating, 1.0, 3, n=100000, mean_block=10, seed=7)
    lr = np.diff(np.log(p), axis=1, prepend=0.0)
    corr = np.corrcoef(lr.T)
    assert corr[0, 1] == pytest.approx(-0.9, abs=0.01)
    assert corr[0, 2] == pytest.approx(0.81, abs=0.01)


def test_touch_counts_paths_that_come_back():
    paths = np.array([[100, 112, 100], [100, 100, 111], [100, 88, 100], [100, 105, 100.0]])
    s = montecarlo.summarize(paths, 100.0, 3, [110.0, 90.0])
    assert s["touch_110"] == 0.5 and s["touch_90"] == 0.25
