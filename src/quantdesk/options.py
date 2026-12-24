"""Black-Scholes pricing, Greeks and strategy evaluation on simulated paths.

A strategy is a list of ``Leg`` objects. ``evaluate`` buys it today at model mid plus
half the bid/ask spread and a commission per contract, marks it to model on each simulated
path after a holding period, sells it with the same costs, and reports the profit distribution.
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

    def contracts(self) -> int:
        """Number of option contracts traded, bought and sold ones alike."""
        return sum(abs(leg.qty) for leg in self.legs)

    def min_payoff(self) -> float:
        """Lowest payoff per share at expiry over all stock prices; ``-inf`` if it has no floor."""
        if sum(leg.qty for leg in self.legs if leg.kind == "call") < 0:
            return -np.inf  # more calls sold than bought: the loss grows with the stock price
        # the payoff is a straight line between strikes, so its minimum is at zero or at a strike
        return min(
            sum(
                leg.qty * max(S - leg.strike if leg.kind == "call" else leg.strike - S, 0.0)
                for leg in self.legs
            )
            for S in (0.0, *(leg.strike for leg in self.legs))
        )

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


def calendar_days(trading_days: int) -> int:
    """Calendar days covered by a holding period in trading days (five trading days = one week)."""
    return int(trading_days * 7 / 5)


def evaluate(
    strategy: Strategy,
    s0: float,
    paths: np.ndarray,
    days_to_expiry: int,
    iv: float,
    r: float = 0.0375,
    hold_trading_days: int = 8,
    hold_calendar_days: int | None = None,
    half_spread: float = 0.05,
    iv_change: float = 0.0,
    multiplier: int = 100,
    commission: float = 0.65,
) -> dict[str, float]:
    """Profit distribution, per strategy, of buying today and selling after the hold.

    ``days_to_expiry`` is in calendar days and must cover the holding period.
    ``hold_calendar_days`` follows from ``hold_trading_days`` unless given. ``iv_change`` shifts
    implied volatility at exit (e.g. -0.05 for a 5-point drop). Negative entry cost means a credit
    received. ``half_spread`` (dollars per share) and ``commission`` (dollars per contract) are paid
    on every contract, at entry and again at exit.

    ``max_risk`` is the largest loss at expiry. It is ``inf`` when more calls are sold than bought;
    ``expected_return`` is then ``nan``, because there is no finite amount at risk to divide by.
    """
    if hold_trading_days < 1:
        raise ValueError("the holding period must be at least one trading day")
    if hold_calendar_days is None:
        hold_calendar_days = calendar_days(hold_trading_days)
    # n trading days span at least n calendar days plus two for every full week
    if hold_calendar_days < hold_trading_days + 2 * (hold_trading_days // 5):
        raise ValueError(f"{hold_trading_days} trading days do not fit in {hold_calendar_days} calendar days")
    if days_to_expiry < max(hold_calendar_days, 1):
        raise ValueError(
            f"the option expires in {days_to_expiry} days, before the {hold_calendar_days}-day hold ends"
        )
    T0 = days_to_expiry / 365
    T1 = (days_to_expiry - hold_calendar_days) / 365
    cost = strategy.contracts() * (half_spread + commission / multiplier)  # per share, one way
    entry = float(strategy.value(s0, T0, r, iv)) + cost
    S_exit = paths[:, hold_trading_days - 1]
    exit_value = strategy.value(S_exit, T1, r, iv + iv_change) - cost
    pnl = (exit_value - entry) * multiplier
    risk = (entry - strategy.min_payoff()) * multiplier
    pnl = np.maximum(pnl, -risk)  # holding to expiry instead of selling never loses more than this
    g = strategy.greeks(s0, T0, r, iv)
    return {
        "entry_cost": entry * multiplier,
        "max_risk": risk,
        "p_profit": float((pnl > 0).mean()),
        "expected_pnl": float(pnl.mean()),
        "expected_return": float(pnl.mean() / risk) if 0 < risk < np.inf else np.nan,
        "median_pnl": float(np.median(pnl)),
        "pnl_q05": float(np.percentile(pnl, 5)),
        "delta": g["delta"] * multiplier,
        "theta_per_day": g["theta"] * multiplier,
        "vega_per_point": g["vega"] * multiplier,
    }
