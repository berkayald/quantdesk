import numpy as np
import pandas as pd
import pytest

from quantdesk import volatility


def test_close_to_close_by_hand():
    """Log returns +1%, -1%: sample standard deviation 0.01 * sqrt(2), times sqrt(252)."""
    close = pd.Series(np.exp([0.0, 0.01, 0.0]))
    assert volatility.close_to_close(close, 2) == pytest.approx(0.01 * np.sqrt(2 * 252))


def test_range_estimators_recover_the_volatility():
    """For Brownian motion with daily variance s^2, E[ln(H/L)^2] = 4 ln2 s^2 and E[ln(C/O)^2] = s^2.

    A day with exactly these values must give back s in both estimators (Parkinson 1980,
    Garman and Klass 1980).
    """
    s = 0.02
    low, close = 100.0, 100.0 * np.exp(0.3 * s)
    day = {"open": close * np.exp(s), "high": low * np.exp(s * np.sqrt(4 * np.log(2))), "low": low, "close": close}
    df = pd.DataFrame([day] * 20)
    assert volatility.parkinson(df) == pytest.approx(s * np.sqrt(252))
    assert volatility.garman_klass(df) == pytest.approx(s * np.sqrt(252))


def test_garch_forecast_closed_form():
    """E[h_{t+k}] = L + (alpha + beta)^k (h_t - L) with L = omega / (1 - alpha - beta) = 2.5."""
    fit = volatility.GarchFit(omega=0.05, alpha=0.08, beta=0.90, nu=6, last_variance=4.0, last_return=0.0)
    expected = 2.5 + 0.98 ** np.arange(10) * 1.5
    assert fit.forecast_variance(10) == pytest.approx(expected)
    assert fit.forecast_vol(10) == pytest.approx(np.sqrt(expected.mean() * 252) / 100)
    assert fit.long_run_vol == pytest.approx(np.sqrt(2.5 * 252) / 100)


def test_fit_garch_recovers_a_known_process():
    """Simulate a GARCH(1,1) here, then compare the fit with the true parameters and variance."""
    rng = np.random.default_rng(8)
    n, omega, alpha, beta, nu = 6000, 0.05, 0.10, 0.85, 8
    z = rng.standard_t(nu, n) * np.sqrt((nu - 2) / nu)
    x, h = np.empty(n), 1.0
    for t in range(n):
        x[t] = np.sqrt(h) * z[t]
        h = omega + alpha * x[t] ** 2 + beta * h
    fit = volatility.fit_garch(pd.Series(x / 100))
    assert fit.alpha == pytest.approx(alpha, abs=0.03)
    assert fit.beta == pytest.approx(beta, abs=0.04)
    assert fit.nu == pytest.approx(nu, rel=0.35)
    assert fit.omega / (1 - fit.persistence) == pytest.approx(omega / (1 - alpha - beta), rel=0.25)
    assert fit.last_return == pytest.approx(x[-1])
    assert fit.last_variance == pytest.approx(h, rel=0.1)  # h is now the true variance of the next day


@pytest.mark.parametrize("estimator", [volatility.parkinson, volatility.garman_klass])
def test_range_estimators_use_only_the_last_n_days(estimator):
    calm = {"open": 100.0, "high": 101.0, "low": 99.5, "close": 100.5}
    wild = {"open": 100.0, "high": 130.0, "low": 80.0, "close": 90.0}
    assert estimator(pd.DataFrame([wild] * 5 + [calm] * 10), 10) == pytest.approx(estimator(pd.DataFrame([calm]), 1))
    assert estimator(pd.DataFrame([wild] * 5 + [calm] * 10), 11) > 2 * estimator(pd.DataFrame([calm]), 1)


def test_close_to_close_uses_only_the_last_n_returns():
    returns = np.r_[0.3, -0.3, [0.01, -0.01] * 10]
    close = pd.Series(np.exp(np.r_[0, np.cumsum(returns)]))
    assert volatility.close_to_close(close, 20) == pytest.approx(0.01 * np.sqrt(20 / 19 * 252))
    assert volatility.close_to_close(close, 21) > 0.5


def test_non_stationary_garch_has_no_long_run_volatility():
    fit = volatility.GarchFit(omega=0.05, alpha=0.2, beta=0.8, nu=6, last_variance=1.0, last_return=0.0)
    assert np.isnan(fit.long_run_vol)
    assert fit.forecast_variance(4) == pytest.approx([1.0, 1.05, 1.10, 1.15])  # grows by omega a day


def test_summary_names_match_their_windows(prices):
    """Each entry is recomputed with numpy from the raw columns and the window in its name."""
    s = volatility.summary(prices)
    r = np.diff(np.log(prices["close"].to_numpy()))
    hl = np.log(prices["high"] / prices["low"]).to_numpy()[-20:] ** 2
    co = np.log(prices["close"] / prices["open"]).to_numpy()[-20:] ** 2
    n, z = len(r), (r - r.mean()) / r.std()
    skew, kurt = (z**3).mean(), (z**4).mean() - 3
    expected = {
        "vol_cc20": r[-20:].std(ddof=1) * 252**0.5,
        "vol_cc60": r[-60:].std(ddof=1) * 252**0.5,
        "vol_all": r.std(ddof=1) * 252**0.5,
        "vol_parkinson20": (hl.mean() / (4 * np.log(2)) * 252) ** 0.5,
        "vol_gk20": ((hl / 2 - (2 * np.log(2) - 1) * co).mean() * 252) ** 0.5,
        # bias-corrected sample skewness and excess kurtosis (Joanes and Gill, 1998)
        "skew": skew * (n * (n - 1)) ** 0.5 / (n - 2),
        "excess_kurtosis": ((n + 1) * kurt + 6) * (n - 1) / ((n - 2) * (n - 3)),
    }
    assert s == pytest.approx(expected)
