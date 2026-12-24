import numpy as np
import pytest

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
