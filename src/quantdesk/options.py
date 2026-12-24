"""Black-Scholes pricing, Greeks and strategy evaluation on simulated paths.

A strategy is a list of ``Leg`` objects. ``evaluate`` buys it today at model mid plus
half the bid/ask spread per leg, marks it to model on each simulated path after a holding
period, sells it at mid minus half the spread, and reports the profit distribution.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def bs_price(S, K, T, r, sigma, kind="call"):
    """European option price (no dividends). Works element-wise on arrays."""
    S = np.asarray(S, dtype=float)
    T = np.maximum(np.asarray(T, dtype=float), 1e-10)
    v = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / v
    d2 = d1 - v
    call = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    if kind == "call":
        return call
    return call - S + K * np.exp(-r * T)  # put via put-call parity


def greeks(S, K, T, r, sigma, kind="call") -> dict[str, float]:
    """Delta, gamma, theta (per calendar day) and vega (per 1 volatility point)."""
    v = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / v
    d2 = d1 - v
    gamma = norm.pdf(d1) / (S * v)
    vega = S * np.sqrt(T) * norm.pdf(d1) / 100
    theta_call = -S * norm.pdf(d1) * sigma / (2 * np.sqrt(T)) - r * K * np.exp(-r * T) * norm.cdf(d2)
    if kind == "call":
        delta, theta = norm.cdf(d1), theta_call
    else:
        delta, theta = norm.cdf(d1) - 1, theta_call + r * K * np.exp(-r * T)
    return {"delta": float(delta), "gamma": float(gamma), "theta": float(theta / 365), "vega": float(vega)}


def implied_vol(price, S, K, T, r, kind="call") -> float:
    """Volatility that makes the Black-Scholes price equal ``price``."""
    return float(brentq(lambda s: bs_price(S, K, T, r, s, kind) - price, 1e-4, 5.0))


@dataclass
class Leg:
    strike: float
    kind: str = "call"  # "call" or "put"
    qty: int = 1  # +1 bought, -1 sold

    def label(self) -> str:
        side = "Buy" if self.qty > 0 else "Sell"
        return f"{side} {abs(self.qty)} {self.strike:g} {self.kind}"


@dataclass
class Strategy:
    name: str
    legs: list[Leg] = field(default_factory=list)

    def value(self, S, T, r, sigma):
        return sum(leg.qty * bs_price(S, leg.strike, T, r, sigma, leg.kind) for leg in self.legs)

    def greeks(self, S, T, r, sigma) -> dict[str, float]:
        tot = {"delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0}
        for leg in self.legs:
            g = greeks(S, leg.strike, T, r, sigma, leg.kind)
            for k in tot:
                tot[k] += leg.qty * g[k]
        return tot


def bull_call_spread(k_low: float, k_high: float) -> Strategy:
    return Strategy(f"Bull call {k_low:g}/{k_high:g}", [Leg(k_low, "call", 1), Leg(k_high, "call", -1)])


def long_call(k: float) -> Strategy:
    return Strategy(f"Long call {k:g}", [Leg(k, "call", 1)])


def evaluate(
    strategy: Strategy,
    s0: float,
    paths: np.ndarray,
    days_to_expiry: int,
    iv: float,
    r: float = 0.0375,
    hold_trading_days: int = 8,
    hold_calendar_days: int = 14,
    half_spread: float = 0.05,
    iv_change: float = 0.0,
    multiplier: int = 100,
) -> dict[str, float]:
    """Profit distribution, per contract, of buying today and selling after the hold.

    ``days_to_expiry`` is in calendar days. ``iv_change`` shifts implied volatility at exit
    (e.g. -0.05 for a 5-point drop). Negative entry cost means a credit received.
    """
    T0 = days_to_expiry / 365
    T1 = max(T0 - hold_calendar_days / 365, 0.0)
    n_legs = len(strategy.legs)
    entry = float(strategy.value(s0, T0, r, iv)) + half_spread * n_legs
    S_exit = paths[:, hold_trading_days - 1]
    exit_value = strategy.value(S_exit, T1, r, iv + iv_change) - half_spread * n_legs
    pnl = (exit_value - entry) * multiplier
    widths = [leg.strike for leg in strategy.legs]
    is_credit = entry < 0
    risk = ((max(widths) - min(widths)) + entry) * multiplier if is_credit else entry * multiplier
    pnl = np.maximum(pnl, -risk)
    g = strategy.greeks(s0, T0, r, iv)
    return {
        "entry_cost": entry * multiplier,
        "max_risk": risk,
        "p_profit": float((pnl > 0).mean()),
        "expected_pnl": float(pnl.mean()),
        "expected_return": float(pnl.mean() / risk),
        "median_pnl": float(np.median(pnl)),
        "pnl_q05": float(np.percentile(pnl, 5)),
        "delta": g["delta"] * multiplier,
        "theta_per_day": g["theta"] * multiplier,
        "vega_per_point": g["vega"] * multiplier,
    }
