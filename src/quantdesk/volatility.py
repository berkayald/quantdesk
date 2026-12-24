"""Realized-volatility estimators and a GARCH(1,1) model with Student-t errors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def log_returns(close: pd.Series) -> pd.Series:
    return np.log(close).diff().dropna()


def close_to_close(close: pd.Series, n: int) -> float:
    """Annualized standard deviation of the last n daily log returns."""
    return float(log_returns(close).iloc[-n:].std() * np.sqrt(TRADING_DAYS))


def parkinson(df: pd.DataFrame, n: int = 20) -> float:
    """High-low range estimator (Parkinson, 1980); uses intraday range, so it is less noisy."""
    hl = np.log(df["high"] / df["low"]) ** 2
    return float(np.sqrt(hl.iloc[-n:].mean() / (4 * np.log(2))) * np.sqrt(TRADING_DAYS))


def garman_klass(df: pd.DataFrame, n: int = 20) -> float:
    """Garman-Klass (1980) estimator using open, high, low and close."""
    hl = np.log(df["high"] / df["low"]) ** 2
    co = np.log(df["close"] / df["open"]) ** 2
    v = 0.5 * hl - (2 * np.log(2) - 1) * co
    return float(np.sqrt(v.iloc[-n:].mean()) * np.sqrt(TRADING_DAYS))


@dataclass
class GarchFit:
    """GARCH(1,1) with Student-t innovations, fitted to returns in percent."""

    omega: float
    alpha: float
    beta: float
    nu: float
    last_variance: float  # conditional variance of the next day, in percent^2
    last_return: float  # last observed return, in percent

    @property
    def persistence(self) -> float:
        return self.alpha + self.beta

    @property
    def long_run_vol(self) -> float:
        """Unconditional annualized volatility (nan when the process is not stationary)."""
        if self.persistence >= 1:
            return float("nan")
        return float(np.sqrt(self.omega / (1 - self.persistence)) / 100 * np.sqrt(TRADING_DAYS))

    def forecast_variance(self, horizon: int) -> np.ndarray:
        """Expected daily variance (percent^2) for each of the next ``horizon`` days."""
        h = np.empty(horizon)
        h[0] = self.last_variance
        for t in range(1, horizon):
            h[t] = self.omega + self.persistence * h[t - 1]
        return h

    def forecast_vol(self, horizon: int) -> float:
        """Annualized volatility expected on average over the next ``horizon`` days."""
        return float(np.sqrt(self.forecast_variance(horizon).mean()) / 100 * np.sqrt(TRADING_DAYS))


def fit_garch(returns: pd.Series) -> GarchFit:
    """Fit GARCH(1,1)-t with zero mean to daily log returns (decimals)."""
    from arch import arch_model

    res = arch_model(returns * 100, vol="GARCH", p=1, q=1, dist="t", mean="Zero").fit(disp="off")
    p = res.params
    fc = res.forecast(horizon=1, reindex=False).variance.values[0, 0]
    return GarchFit(
        omega=float(p["omega"]),
        alpha=float(p["alpha[1]"]),
        beta=float(p["beta[1]"]),
        nu=float(p["nu"]),
        last_variance=float(fc),
        last_return=float(returns.iloc[-1] * 100),
    )


def summary(df: pd.DataFrame) -> dict[str, float]:
    c = df["close"]
    r = log_returns(c)
    out = {
        "vol_cc20": close_to_close(c, 20),
        "vol_cc60": close_to_close(c, 60),
        "vol_all": float(r.std() * np.sqrt(TRADING_DAYS)),
        "vol_parkinson20": parkinson(df),
        "vol_gk20": garman_klass(df),
        "skew": float(r.skew()),
        "excess_kurtosis": float(r.kurt()),
    }
    return out
