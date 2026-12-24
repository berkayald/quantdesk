import math

import numpy as np
import pytest
from scipy.integrate import quad

from quantdesk import options

S, K, T, R, SIG = 21.14, 20.0, 87 / 365, 0.0375, 0.51


def test_put_call_parity():
    c = options.bs_price(S, K, T, R, SIG, "call")
    p = options.bs_price(S, K, T, R, SIG, "put")
    assert c - p == pytest.approx(S - K * np.exp(-R * T), abs=1e-10)


def test_lower_bound_of_call():
    # course rule: c >= S - K e^{-rT}
    assert options.bs_price(S, K, T, R, SIG) >= S - K * np.exp(-R * T)


def test_delta_matches_finite_difference():
    h = 1e-4
    fd = (options.bs_price(S + h, K, T, R, SIG) - options.bs_price(S - h, K, T, R, SIG)) / (2 * h)
    assert options.greeks(S, K, T, R, SIG)["delta"] == pytest.approx(fd, rel=1e-5)


def test_implied_vol_roundtrip():
    price = options.bs_price(S, K, T, R, SIG)
    assert options.implied_vol(price, S, K, T, R) == pytest.approx(SIG, rel=1e-6)


def test_spread_known_values():
    # the NASA example from the spread explainer: about $171 cost, $229 max gain
    s = options.bull_call_spread(20, 24)
    mid = float(s.value(S, T, R, SIG))
    assert (mid + 0.10) * 100 == pytest.approx(171, abs=1)


def test_evaluate_caps_loss_at_cost():
    paths = np.full((1000, 10), 1.0)  # price collapses to 1
    res = options.evaluate(options.bull_call_spread(20, 24), S, paths, 87, SIG)
    assert res["pnl_q05"] >= -res["max_risk"] - 1e-9
    assert res["p_profit"] == 0.0


def call_by_hand(s, k, t, r, sigma):
    """Black-Scholes call written with ``math.erf`` only, independent of the package."""
    d1 = (math.log(s / k) + (r + sigma**2 / 2) * t) / (sigma * math.sqrt(t))
    d2 = d1 - sigma * math.sqrt(t)
    return s * (1 + math.erf(d1 / 2**0.5)) / 2 - k * math.exp(-r * t) * (1 + math.erf(d2 / 2**0.5)) / 2


# 14 calendar days to expiry and a 14-day hold: the exit value is the plain payoff
AT_EXPIRY = dict(days_to_expiry=14, iv=SIG, r=R, hold_trading_days=8, hold_calendar_days=14)
FREE = dict(half_spread=0.0, commission=0.0)


def at(price):
    return np.full((10, 8), float(price))


def test_short_call_loses_when_the_stock_rises():
    naked = options.Strategy("Short call", [options.Leg(21, "call", -1)])
    res = options.evaluate(naked, S, at(40), **AT_EXPIRY, **FREE)
    credit = call_by_hand(S, 21, 14 / 365, R, SIG)
    assert res["expected_pnl"] == pytest.approx((credit - 19) * 100)
    assert res["p_profit"] == 0.0
    assert res["max_risk"] == math.inf and math.isnan(res["expected_return"])


def test_ratio_spread_has_unlimited_risk():
    ratio = options.Strategy("1x2", [options.Leg(20), options.Leg(24, "call", -2)])
    res = options.evaluate(ratio, S, at(40), **AT_EXPIRY, **FREE)
    debit = call_by_hand(S, 20, 14 / 365, R, SIG) - 2 * call_by_hand(S, 24, 14 / 365, R, SIG)
    assert res["max_risk"] == math.inf
    assert res["expected_pnl"] == pytest.approx((20 - 2 * 16 - debit) * 100)


def test_credit_spread_risk_is_width_minus_credit():
    bear = options.Strategy("Bear call", [options.Leg(20, "call", -1), options.Leg(24)])
    res = options.evaluate(bear, S, at(40), **AT_EXPIRY, **FREE)
    credit = call_by_hand(S, 20, 14 / 365, R, SIG) - call_by_hand(S, 24, 14 / 365, R, SIG)
    assert res["max_risk"] == pytest.approx((4 - credit) * 100)
    assert res["expected_pnl"] == pytest.approx(-res["max_risk"])


def test_short_put_risk_is_strike_minus_credit():
    short_put = options.Strategy("Short put", [options.Leg(20, "put", -1)])
    res = options.evaluate(short_put, S, at(1e-9), **AT_EXPIRY, **FREE)
    credit = call_by_hand(S, 20, 14 / 365, R, SIG) - S + 20 * math.exp(-R * 14 / 365)
    assert res["max_risk"] == pytest.approx((20 - credit) * 100)
    assert res["expected_pnl"] == pytest.approx(-res["max_risk"])


@pytest.mark.parametrize(
    "legs, contracts",
    [([(21, 1)], 1), ([(21, 5)], 5), ([(20, 1), (24, -1)], 2), ([(20, 1), (24, -2)], 3)],
)
def test_costs_are_paid_per_contract_both_ways(legs, contracts):
    strat = options.Strategy("x", [options.Leg(k, "call", q) for k, q in legs])
    free = options.evaluate(strat, S, at(23), 87, SIG, **FREE)
    paid = options.evaluate(strat, S, at(23), 87, SIG, half_spread=0.05, commission=0.65)
    assert paid["entry_cost"] - free["entry_cost"] == pytest.approx(contracts * 5.65)
    assert free["expected_pnl"] - paid["expected_pnl"] == pytest.approx(contracts * 2 * 5.65)


def test_hold_past_expiry_is_rejected():
    """The option would be sold at a stock price from after its expiry."""
    ramp = np.tile(np.r_[21.0, 21.0, 21.0, np.full(5, 40.0)], (5, 1))
    with pytest.raises(ValueError, match="expires in 3 days"):
        options.evaluate(options.long_call(21), 21.0, ramp, 3, SIG, hold_calendar_days=11)
    with pytest.raises(ValueError, match="do not fit"):
        options.evaluate(options.long_call(21), 21.0, ramp, 3, SIG, hold_calendar_days=3)


def price_by_integration(s, k, t, r, sigma, kind):
    """Discounted expected payoff under the lognormal density, without the Black-Scholes formula."""
    sd = sigma * math.sqrt(t)
    strike_z = (math.log(k / s) - (r - sigma**2 / 2) * t) / sd  # the kink of the payoff

    def integrand(z):
        stock = s * math.exp((r - sigma**2 / 2) * t + sd * z)
        payoff = stock - k if kind == "call" else k - stock
        return payoff * math.exp(-(z**2) / 2) / math.sqrt(2 * math.pi)

    lo, hi = (strike_z, 12.0) if kind == "call" else (-12.0, strike_z)
    return math.exp(-r * t) * quad(integrand, lo, hi, epsabs=1e-12, epsrel=1e-12)[0]


CASES = [(42, 40, 0.5, 0.10, 0.20), (21.14, 24, 0.24, 0.0375, 0.51), (100, 80, 1.5, 0.02, 0.35)]


def test_textbook_prices():
    # Hull, Options, Futures and Other Derivatives, Black-Scholes-Merton chapter: 4.76 and 0.81
    assert options.bs_price(42, 40, 0.5, 0.10, 0.20, "call") == pytest.approx(4.76, abs=0.005)
    assert options.bs_price(42, 40, 0.5, 0.10, 0.20, "put") == pytest.approx(0.81, abs=0.005)


def test_textbook_greeks():
    # Hull, Greek letters chapter: S=49, K=50, r=5%, sigma=20%, 20 weeks
    g = options.greeks(49, 50, 0.3846, 0.05, 0.20)
    assert g["delta"] == pytest.approx(0.522, abs=0.0005)
    assert g["gamma"] == pytest.approx(0.066, abs=0.0005)
    assert g["theta"] * 365 == pytest.approx(-4.31, abs=0.005)
    assert g["vega"] * 100 == pytest.approx(12.1, abs=0.05)


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("case", CASES)
def test_price_matches_integration(case, kind):
    assert options.bs_price(*case, kind) == pytest.approx(price_by_integration(*case, kind), abs=1e-8)


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("case", CASES)
def test_greeks_match_differences_of_integrated_price(case, kind):
    s, k, t, r, sigma = case

    def p(ds=0.0, dt=0.0, dv=0.0):
        return price_by_integration(s + ds, k, t + dt, r, sigma + dv, kind)

    h = s * 1e-3
    g = options.greeks(*case, kind)
    assert g["delta"] == pytest.approx((p(ds=h) - p(ds=-h)) / (2 * h), rel=1e-4)
    assert g["gamma"] == pytest.approx((p(ds=h) - 2 * p() + p(ds=-h)) / h**2, rel=1e-3)
    assert g["theta"] == pytest.approx(-(p(dt=1e-4) - p(dt=-1e-4)) / 2e-4 / 365, rel=1e-4)
    assert g["vega"] == pytest.approx((p(dv=1e-4) - p(dv=-1e-4)) / 2e-4 / 100, rel=1e-4)


def test_evaluate_uses_the_exit_day_and_remaining_time():
    """Flat stock at 21 on day 8 only: entry with 87 days left, exit with 87 - 11 = 76 (8 trading days)."""
    paths = np.full((10, 20), 60.0)
    paths[:, 7] = 21.0
    res = options.evaluate(options.long_call(21), S, paths, 87, SIG, r=R, **FREE)
    entry, exit_ = call_by_hand(S, 21, 87 / 365, R, SIG), call_by_hand(21, 21, 76 / 365, R, SIG)
    assert res["entry_cost"] == pytest.approx(entry * 100)
    assert res["expected_pnl"] == pytest.approx((exit_ - entry) * 100)


def test_profit_statistics_by_hand():
    """Exit prices are chosen so that the profits are exactly these dollars, held to expiry."""
    pnl = np.array([-120, -90, -70, -50, -30, -10, -4, -3, -2, -1, 1, 2, 3, 5, 10, 20, 40, 80, 200, 500, 900.0])
    entry = call_by_hand(S, 20, 14 / 365, R, SIG)
    paths = np.tile((20 + entry + pnl / 100)[:, None], (1, 8))
    res = options.evaluate(options.long_call(20), S, paths, **AT_EXPIRY, **FREE)
    assert res["p_profit"] == pytest.approx(11 / 21)
    assert res["median_pnl"] == pytest.approx(1)
    assert res["pnl_q05"] == pytest.approx(-90)  # the 5% point of 21 values is the second smallest
    assert res["expected_pnl"] == pytest.approx(pnl.mean())
    assert res["expected_return"] == pytest.approx(pnl.mean() / (entry * 100))


def test_worthless_option_loses_the_entry_cost_and_no_exit_cost():
    res = options.evaluate(options.long_call(20), S, at(1), **AT_EXPIRY, half_spread=0.05, commission=0.65)
    entry = call_by_hand(S, 20, 14 / 365, R, SIG) * 100 + 5.65
    assert res["expected_pnl"] == pytest.approx(-entry)
    assert res["max_risk"] == pytest.approx(entry)


def test_implied_volatility_change_moves_the_exit_price():
    res = options.evaluate(options.long_call(21), S, at(22), 87, SIG, r=R, iv_change=-0.10, **FREE)
    entry, exit_ = call_by_hand(S, 21, 87 / 365, R, SIG), call_by_hand(22, 21, 76 / 365, R, SIG - 0.10)
    assert res["expected_pnl"] == pytest.approx((exit_ - entry) * 100)


def test_position_greeks_count_quantity_and_contract_size():
    """Differences of the hand-written price of a 1x2 position, times 100 shares."""

    def value(s=S, t=87 / 365, v=SIG):
        return 100 * (call_by_hand(s, 20, t, R, v) - 2 * call_by_hand(s, 24, t, R, v))

    ratio = options.Strategy("1x2", [options.Leg(20), options.Leg(24, "call", -2)])
    res = options.evaluate(ratio, S, at(22), 87, SIG, r=R)
    h = 1e-4
    assert res["delta"] == pytest.approx((value(s=S + h) - value(s=S - h)) / (2 * h), rel=1e-5)
    theta = -(value(t=87 / 365 + h) - value(t=87 / 365 - h)) / (2 * h) / 365
    assert res["theta_per_day"] == pytest.approx(theta, rel=1e-4)
    assert res["vega_per_point"] == pytest.approx((value(v=SIG + h) - value(v=SIG - h)) / (2 * h) / 100, rel=1e-4)


@pytest.mark.parametrize("sigma", [0.08, 1.5, 3.0])
def test_implied_vol_far_from_the_usual_range(sigma):
    assert options.implied_vol(call_by_hand(S, K, T, R, sigma), S, K, T, R) == pytest.approx(sigma, rel=1e-6)


def test_fair_price_without_costs_earns_nothing():
    """With a zero rate, an option bought and sold at its fair price has an expected profit of zero.

    The stock moves for 11 calendar days, the default for 8 trading days; the time value must
    shrink over the same period.
    """
    rng = np.random.default_rng(9)
    z = rng.standard_normal(200_000)
    z = np.concatenate([z, -z])
    sd = SIG * math.sqrt(11 / 365)
    paths = np.tile((S * np.exp(sd * z - sd**2 / 2))[:, None], (1, 8))
    res = options.evaluate(options.long_call(21), S, paths, 87, SIG, r=0.0, **FREE)
    assert res["expected_pnl"] == pytest.approx(0, abs=1.0)  # 14 calendar days would give about -4


def test_calendar_days():
    assert [options.calendar_days(n) for n in (1, 5, 8, 10, 21)] == [1, 7, 11, 14, 29]


def test_hold_must_be_at_least_one_day():
    with pytest.raises(ValueError, match="at least one trading day"):
        options.evaluate(options.long_call(21), S, at(21), 87, SIG, hold_trading_days=0)


def test_leg_labels_and_named_strategies():
    assert options.Leg(20, "put", -2).label() == "Sell 2 20 put"
    spread = options.bull_call_spread(20, 24)
    assert [leg.label() for leg in spread.legs] == ["Buy 1 20 call", "Sell 1 24 call"]
    assert options.long_call(21).legs == [options.Leg(21, "call", 1)]


def test_call_minus_put_behaves_like_a_forward():
    """c - p = S - K e^(-rT): delta 1, no gamma or vega, and theta is the interest on the strike."""
    forward = options.Strategy("Synthetic forward", [options.Leg(K), options.Leg(K, "put", -1)])
    assert forward.value(S, T, R, SIG) == pytest.approx(S - K * math.exp(-R * T))
    theta = -R * K * math.exp(-R * T) / 365
    expected = {"delta": 1, "gamma": 0, "theta": theta, "vega": 0}
    assert forward.greeks(S, T, R, SIG) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("trading, calendar", [(1, 1), (4, 4), (5, 7), (8, 10), (10, 14)])
def test_shortest_calendar_span_of_a_hold(trading, calendar):
    """Five trading days always contain a weekend; one calendar day less is impossible."""
    paths = np.full((5, 10), S)
    kwargs = dict(days_to_expiry=30, iv=SIG, hold_trading_days=trading)
    options.evaluate(options.long_call(21), S, paths, **kwargs, hold_calendar_days=calendar)
    with pytest.raises(ValueError, match="do not fit"):
        options.evaluate(options.long_call(21), S, paths, **kwargs, hold_calendar_days=calendar - 1)


@pytest.mark.parametrize("strike", [16, 21, 28])
def test_implied_vol_is_the_same_for_call_and_put(strike):
    """Put-call parity fixes the put price, so both options must give back one volatility."""
    call = call_by_hand(S, strike, T, R, SIG)
    put = call - S + strike * math.exp(-R * T)
    assert options.implied_vol(call, S, strike, T, R, "call") == pytest.approx(SIG, rel=1e-6)
    assert options.implied_vol(put, S, strike, T, R, "put") == pytest.approx(SIG, rel=1e-6)


def test_return_of_a_credit_spread_is_measured_on_the_risk():
    """The most a 20/24 bear call can earn is the credit, on a risk of 4 minus the credit."""
    bear = options.Strategy("Bear call", [options.Leg(20, "call", -1), options.Leg(24)])
    res = options.evaluate(bear, S, at(10), **AT_EXPIRY, **FREE)
    credit = call_by_hand(S, 20, 14 / 365, R, SIG) - call_by_hand(S, 24, 14 / 365, R, SIG)
    assert res["expected_return"] == pytest.approx(credit / (4 - credit))
