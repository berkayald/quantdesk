import numpy as np
import pandas as pd
import pytest
from scipy.stats import t as student_t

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


def test_summary_by_hand():
    """Day 2 holds the prices 90 to 110 in steps of one; day 3 must be ignored."""
    day2 = np.arange(90.0, 111.0)
    paths = np.column_stack([np.full(21, 100.0), day2, np.full(21, 500.0)])
    s = montecarlo.summarize(paths, 98.0, 2, [109.0, 91.0])
    assert [s[k] for k in ("q05", "q25", "median", "q75", "q95")] == pytest.approx([91, 95, 100, 105, 109])
    assert s["p_up"] == pytest.approx(12 / 21)  # 99 to 110
    assert s["touch_109"] == pytest.approx(2 / 21) and s["touch_91"] == pytest.approx(2 / 21)


def test_touch_below_counts_paths_that_recover():
    paths = np.array([[100, 88, 100], [100, 95, 100.0]])
    assert montecarlo.summarize(paths, 100.0, 3, [90.0])["touch_90"] == 0.5


@pytest.mark.parametrize("horizon", [1, 5, 40])
def test_garch_variance_follows_the_closed_form(horizon):
    """E[h_k] = L + (alpha + beta)^(k-1) (h_1 - L), with L = omega / (1 - alpha - beta) = 1."""
    fit = volatility.GarchFit(omega=0.1, alpha=0.1, beta=0.8, nu=50, last_variance=4.0, last_return=0.0)
    lr = np.diff(np.log(montecarlo.garch_t(fit, 1.0, horizon, n=100000, seed=8)), axis=1, prepend=0.0) * 100
    assert lr[:, -1].var() == pytest.approx(1 + 0.9 ** (horizon - 1) * 3, rel=0.04)


def test_volatility_cap_limits_later_days():
    """An exploding fit stays at the cap of 50% a year from the second day on."""
    fit = volatility.GarchFit(omega=100.0, alpha=0.1, beta=0.9, nu=50, last_variance=100.0, last_return=0.0)
    lr = np.diff(np.log(montecarlo.garch_t(fit, 1.0, 6, n=50000, vol_cap=0.5, seed=9)), axis=1, prepend=0.0)
    assert lr[:, 1:].std(axis=0) * np.sqrt(252) == pytest.approx(np.full(5, 0.5), rel=0.03)


def test_bootstrap_draws_every_historical_day_equally():
    """Three equally likely moves; only the mean and the martingale correction shift them."""
    history = pd.Series([-0.02, 0.0, 0.05] * 50)
    lr = np.log(montecarlo.block_bootstrap(history, 1.0, 1, n=60000, seed=10)[:, 0])
    values, counts = np.unique(lr.round(10), return_counts=True)
    assert np.diff(values) == pytest.approx([0.02, 0.05])
    assert counts / 60000 == pytest.approx(np.full(3, 1 / 3), abs=0.01)


@pytest.mark.parametrize("simulate", ["gbm", "bootstrap", "garch"])
def test_prices_scale_with_the_start_and_repeat_with_the_seed(simulate, prices):
    r = volatility.log_returns(prices["close"])
    fit = volatility.GarchFit(omega=0.1, alpha=0.1, beta=0.8, nu=6, last_variance=1.0, last_return=0.0)

    def run(s0, seed):
        return {
            "gbm": lambda: montecarlo.gbm(s0, 0.3, 10, n=200, seed=seed),
            "bootstrap": lambda: montecarlo.block_bootstrap(r, s0, 10, n=200, seed=seed),
            "garch": lambda: montecarlo.garch_t(fit, s0, 10, n=200, seed=seed),
        }[simulate]()

    assert run(50.0, 1) == pytest.approx(run(100.0, 1) / 2)
    assert not np.allclose(run(100.0, 1), run(100.0, 2))


def test_bootstrap_blocks_run_forward_in_time():
    """In the repeating history 0, 1, 2 a move is followed by the next one unless a new block starts."""
    history = pd.Series([0.0, 0.01, 0.02] * 60)
    lr = np.diff(np.log(montecarlo.block_bootstrap(history, 1.0, 2, n=60000, seed=11)), axis=1, prepend=0.0)
    first, second = (np.unique(day.round(8), return_inverse=True)[1] for day in lr.T)
    follows = ((second - first) % 3 == 1).mean()
    assert follows == pytest.approx(0.9 + 0.1 / 3, abs=0.006)  # a new block lands there one time in three


@pytest.mark.parametrize("model", ["gbm", "garch"])
def test_every_day_is_a_fair_game(model):
    """The average price equals the start on each single day, also while the volatility still changes."""
    fit = volatility.GarchFit(omega=0.1, alpha=0.05, beta=0.75, nu=8, last_variance=60.0, last_return=0.0)
    if model == "garch":
        paths = montecarlo.garch_t(fit, 100.0, 15, n=100000)
    else:
        paths = montecarlo.gbm(100.0, 0.9, 15, n=100000)
    error = paths.std(axis=0) / 100000**0.5
    assert (np.abs(paths.mean(axis=0) - 100) < 4 * error).all()


@pytest.mark.parametrize("nu", [10, 100])
def test_garch_shocks_have_student_t_tails(nu):
    """Beyond four standard deviations, against the exact Student-t probability."""
    fit = volatility.GarchFit(omega=0.1, alpha=0.1, beta=0.8, nu=nu, last_variance=1.0, last_return=0.0)
    shocks = np.log(montecarlo.garch_t(fit, 1.0, 1, n=2_000_000, seed=12)[:, 0]) * 100
    expected = 2 * student_t.sf(4 * (nu / (nu - 2)) ** 0.5, nu)
    count = (np.abs(shocks) > 4).sum()
    assert count == pytest.approx(expected * 2_000_000, abs=5 * (expected * 2_000_000) ** 0.5)


def test_bootstrap_wraps_from_the_last_day_to_the_first():
    """One endless block over a 7-day history must visit every day again after 7 steps."""
    history = pd.Series(np.arange(7) * 0.01)
    lr = np.diff(np.log(montecarlo.block_bootstrap(history, 1.0, 15, n=5000, mean_block=1e12)), axis=1)
    assert lr[:, 7:] == pytest.approx(lr[:, :7], abs=2e-3)  # only the martingale correction differs
