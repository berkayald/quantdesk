import numpy as np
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
