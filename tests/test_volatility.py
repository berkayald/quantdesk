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
    assert fit.last_variance == pytest.approx(h, rel=0.1)  # h is now the true variance of the next day
