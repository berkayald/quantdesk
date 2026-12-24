import numpy as np
import pytest
import statsmodels.api as sm

from quantdesk import evaluation as ev


def test_qlike_by_hand():
    """QLIKE is x - ln(x) - 1 with x = outcome / forecast; zero only for a perfect forecast."""
    assert ev.qlike(0.04, 0.04) == 0
    assert ev.qlike(0.08, 0.04) == pytest.approx(2 - np.log(2) - 1)
    assert ev.qlike([0.02], [0.04])[0] == pytest.approx(0.5 + np.log(2) - 1)
    assert ev.qlike(4.0, 2.0) == pytest.approx(ev.qlike(0.04, 0.02))  # the unit does not matter
    assert ev.qlike(0.04, 0.02) > ev.qlike(0.04, 0.08)  # too low is worse than too high


def test_the_true_variance_has_the_lowest_qlike_even_with_a_noisy_outcome():
    noisy = 0.04 * np.random.default_rng(0).chisquare(3, 200_000) / 3
    losses = {f: ev.qlike(noisy, f).mean() for f in (0.03, 0.036, 0.04, 0.044, 0.05)}
    assert min(losses, key=losses.get) == 0.04


def test_long_run_variance_and_dm_against_statsmodels():
    rng = np.random.default_rng(2)
    n, h = 600, 21
    d = np.convolve(rng.standard_normal(n + 20), np.ones(21), "valid") / 21 + 0.05
    base = rng.uniform(1, 2, n)
    fit = sm.OLS(d, np.ones(n)).fit(cov_type="HAC", cov_kwds={"maxlags": 42, "use_correction": False})
    assert ev.long_run_variance(d, 42) == pytest.approx(fit.bse[0] ** 2 * n)
    got = ev.diebold_mariano(base, base - d, h, 42)
    factor = np.sqrt((n + 1 - 42 + 21 * 20 / n) / n)
    assert got.gain == pytest.approx(d.mean())
    assert got.t == pytest.approx(fit.tvalues[0] * factor)
    assert got.n == n
    swapped = ev.diebold_mariano(base - d, base, h, 42)
    assert (swapped.gain, swapped.t, swapped.p) == pytest.approx((-got.gain, -got.t, got.p))


def test_dm_equals_the_t_test_without_overlap():
    """With one day ahead and no lags it is the ordinary t test of the mean."""
    from scipy.stats import ttest_1samp

    d = np.random.default_rng(3).standard_normal(50) + 0.2
    got = ev.diebold_mariano(d, np.zeros(50), horizon=1, lags=0)
    expected = ttest_1samp(d, 0)
    assert (got.t, got.p) == pytest.approx((expected.statistic, expected.pvalue))


def test_dm_false_alarms_with_overlapping_targets():
    """Two equally good forecasts: about 5% false alarms. Without the lags there would be far more."""
    rng = np.random.default_rng(5)
    p = {0: [], 42: []}
    for _ in range(400):
        d = np.convolve(rng.standard_normal(3020), np.ones(21), "valid")
        for lags in p:
            p[lags].append(ev.diebold_mariano(d, 0 * d, 21, lags).p)
    assert (np.array(p[42]) < 0.05).mean() < 0.10
    assert (np.array(p[0]) < 0.05).mean() > 0.40


def test_dm_errors():
    with pytest.raises(ValueError, match="too few"):
        ev.diebold_mariano(np.arange(42.0), np.zeros(42), 21, 42)
    with pytest.raises(ValueError, match="do not vary"):
        ev.diebold_mariano(np.ones(100), np.ones(100), 21, 42)


def test_holm_by_hand():
    """Sorted p-values times 3, 2, 1, never decreasing and never above one."""
    assert ev.holm({"a": 0.03, "b": 0.01, "c": 0.02}) == pytest.approx({"b": 0.03, "c": 0.04, "a": 0.04})
    assert ev.holm({"a": 0.7, "b": 0.6}) == {"b": 1.0, "a": 1.0}
