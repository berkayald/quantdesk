"""The three price rules, the excess return, the costs, the shift test and the decision."""

import dataclasses
import math

import numpy as np
import pandas as pd
import pytest

from quantdesk import price_action as pa
from quantdesk import price_action_sim as sim

K1, K2, K3 = pa.RULES


def prices(open_, high=None, low=None, close=None, start="2000-01-03"):
    """Prices from arrays of days by funds; a flat day around the open where nothing else is given."""
    open_ = np.asarray(open_, dtype=float).reshape(len(open_), -1)
    index = pd.bdate_range(start, periods=len(open_))
    names = [f"F{i}" for i in range(open_.shape[1])]

    def table(values):
        return pd.DataFrame(open_ if values is None else np.asarray(values, float).reshape(open_.shape), index, names)

    return pa.Prices(table(None), table(high), table(low), table(close), pd.DataFrame(True, index, names))


def random_prices(seed=0, days=400, funds=3):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (days, funds)), axis=0))
    open_ = close * np.exp(rng.normal(0, 0.008, close.shape))
    top, bottom = np.maximum(open_, close), np.minimum(open_, close)
    high, low = top * np.exp(rng.exponential(0.004, close.shape)), bottom / np.exp(rng.exponential(0.004, close.shape))
    return prices(open_, high, low, close)


def starts(p, first="2000-01-01"):
    return dict.fromkeys(p.close.columns, first)


# --- signals


def day(low, high, close, before=25, base=100.0):
    """Quiet days with lows of 99 and highs of 101, then one day as given."""
    n = before + 1
    return prices(
        np.full(n, base), np.r_[np.full(before, 101.0), high], np.r_[np.full(before, 99.0), low],
        np.r_[np.full(before, base), close],
    )  # fmt: skip


@pytest.mark.parametrize(
    "low, high, close, signal",
    [
        (98.0, 100.0, 99.5, True),
        (99.0, 101.0, 100.5, False),  # as low as before, not lower
        (98.995, 100.0, 99.8, False),  # lower by less than 0.01%
        (97.0, 99.0, 98.9, False),  # closes in the upper half, but below the old low
        (98.0, 102.0, 99.9, False),  # closes in the lower half of the day
        (98.0, 100.0, 99.0, False),  # closes exactly at the old low, which is also the middle
    ],
)
def test_sweep(low, high, close, signal):
    assert pa.sweep_signal(day(low, high, close)).iloc[-1, 0] == signal


@pytest.mark.parametrize("close, signal", [(101.5, True), (101.0, False), (101.005, False), (101.02, True)])
def test_breakout_compares_the_close_with_the_highest_price_of_60_days(close, signal):
    assert pa.breakout_signal(day(99.0, 103.0, close, before=60)).iloc[-1, 0] == signal


@pytest.mark.parametrize("rule, window", [(pa.sweep_signal, 20), (pa.breakout_signal, 60)])
def test_the_window_has_exactly_the_days_before(rule, window):
    """An extreme price blocks the signal as long as it is among the last 20 or 60 days, and not on the day after."""
    for back, signal in ((window, False), (window + 1, True)):
        p = day(98.0, 103.0, 102.5, before=80)
        p.low.iloc[-1 - back, 0], p.high.iloc[-1 - back, 0] = 90.0, 110.0
        assert rule(p).iloc[-1, 0] == signal


@pytest.mark.parametrize("rule, window", [(pa.sweep_signal, 20), (pa.breakout_signal, 60)])
def test_a_window_needs_90_percent_valid_days(rule, window):
    for missing, signal in ((window // 10, True), (window // 10 + 1, False)):
        p = day(98.0, 103.0, 102.5, before=80)
        p.valid.iloc[-1 - missing : -1, 0] = False
        p.low.iloc[-2, 0], p.high.iloc[-2, 0] = 1.0, 999.0  # an invalid day is not looked at
        assert rule(p).iloc[-1, 0] == signal


def test_an_invalid_day_gives_no_signal():
    p = day(98.0, 103.0, 102.5, before=80)
    p.valid.iloc[-1, 0] = False
    assert not pa.sweep_signal(p).iloc[-1, 0] and not pa.breakout_signal(p).iloc[-1, 0]


def test_weekly_signal_uses_first_open_and_last_close():
    """Three weeks; the second one has no Monday and no Friday."""
    p = prices(np.arange(100.0, 115.0), close=np.arange(100.0, 115.0) + 0.5)
    keep = [i for i in range(15) if i not in (5, 9)]
    p = pa.Prices(*(getattr(p, f.name).iloc[keep].copy() for f in dataclasses.fields(p)))
    first, last = pa.weeks(p.close.index)
    assert list(p.close.index[first].day) == [3, 11, 17] and list(p.close.index[last].day) == [7, 13, 21]
    assert pa.weekly_signal(p)["F0"].to_list() == [False, True, True]
    p.close.iloc[last[1], 0] = 100.0 * (1 + 0.5e-4)  # above the open of the first Monday by less than 0.01%
    assert pa.weekly_signal(p)["F0"].to_list() == [False, False, True]
    p.close.iloc[last[1], 0] = 100.02
    assert pa.weekly_signal(p)["F0"].to_list() == [False, True, True]
    p.valid.iloc[0, 0] = False
    assert pa.weekly_signal(p)["F0"].to_list() == [False, False, True]


def test_weeks_across_a_new_year():
    index = pd.bdate_range("2019-12-30", "2020-01-10")
    first, last = pa.weeks(index)
    assert first.tolist() == [0, 5] and last.tolist() == [4, 9]


def all_signals(p):
    return pa.weekly_signal(p), pa.sweep_signal(p), pa.breakout_signal(p)


@pytest.mark.parametrize("cut", [100, 203, 301])
def test_no_signal_knows_the_future(cut):
    """All later prices are replaced by nonsense."""
    p, q = random_prices(), random_prices(seed=9)
    fields = ("open", "high", "low", "close")
    mixed = pa.Prices(*(pd.concat([getattr(p, f)[:cut], 7 * getattr(q, f)[cut:]]) for f in fields), p.valid)
    day_ = p.close.index[cut - 1]
    for kind, (real, other) in enumerate(zip(all_signals(p), all_signals(mixed), strict=True)):
        known = real.index <= day_
        if kind == 0:  # a week is known when its last day is over
            known = p.close.index[pa.weeks(p.close.index)[1]] <= day_
        assert real[known].equals(other[known]) and real.to_numpy().any() and not real.equals(other)


def test_a_later_dividend_changes_no_signal():
    """It makes all earlier prices smaller by one factor."""
    p = random_prices()
    paid = pd.Series(np.where(np.arange(400) < 250, 0.97, 1.0), p.close.index)
    for cut in (250,):
        q = pa.Prices(*(getattr(p, f).mul(paid, axis=0) for f in ("open", "high", "low", "close")), p.valid)
        for real, other in zip(all_signals(p), all_signals(q), strict=True):
            before = real.index < p.close.index[cut - 5]
            assert real[before].equals(other[before])


# --- trades


def ones(p, *days):
    signal = pd.DataFrame(False, p.close.index, p.close.columns)
    signal.iloc[list(days), 0] = True
    return signal


def test_daily_trade_starts_at_the_next_open_and_ends_at_the_tenth_close():
    p = prices(np.arange(100.0, 140.0), close=np.arange(100.0, 140.0) + 0.5)
    s = pa.daily_sample(p, ones(p, 3), starts(p))
    assert np.flatnonzero(s.entries["F0"]).tolist() == [4]
    assert s.returns["F0"].iloc[4] == pytest.approx(113.5 / 104 - 1) and s.ends.iloc[4] == p.close.index[13]
    assert s.returns["F0"].notna().sum() == 31  # the last nine days are too late for ten
    assert s.lags == 20 and not s.joined
    late = pa.daily_sample(p, ones(p, 3), starts(p), at_close=True)
    assert late.returns["F0"].iloc[4] == pytest.approx(113.5 / 104.5 - 1)


def test_signals_during_a_trade_are_left_out():
    """A signal on the last day of a trade counts, because the next open comes after its close."""
    p = prices(np.full(60, 100.0))
    s = pa.daily_sample(p, ones(p, 3, 4, 12, 13, 14, 30), starts(p))
    assert np.flatnonzero(s.entries["F0"]).tolist() == [4, 14, 31]


def test_signals_of_one_fund_do_not_block_another():
    entries = np.zeros((30, 2), dtype=bool)
    entries[3, 0] = entries[5, 1] = True
    assert (pa.without_overlap(entries) == entries).all()


def test_an_entry_without_a_price_opens_no_trade():
    p = prices(np.full(60, 100.0))
    p.valid.iloc[4, 0] = False
    s = pa.daily_sample(p, ones(p, 3, 4), starts(p))
    assert np.flatnonzero(s.entries["F0"]).tolist() == [5]


def test_no_trade_before_the_start_of_a_fund():
    p = prices(np.full(60, 100.0))
    first = str(p.close.index[20].date())
    s = pa.daily_sample(p, ones(p, 18, 19), starts(p, first))
    assert np.flatnonzero(s.entries["F0"]).tolist() == [20]  # the earlier signal does not block it either
    assert s.returns["F0"].iloc[:20].isna().all() and s.returns["F0"].iloc[20:51].notna().all()
    mondays = p.close.index[pa.weeks(p.close.index)[0]]
    w = pa.weekly_sample(p, pd.DataFrame(True, mondays, p.close.columns), starts(p, first))
    assert w.entries["F0"].to_list() == [False] * 4 + [True] * 8 and w.returns["F0"].iloc[:4].isna().all()


def test_weekly_trade_goes_from_open_to_open():
    p = prices(np.arange(100.0, 120.0), close=np.arange(100.0, 120.0) + 0.5)
    first, _ = pa.weeks(p.close.index)
    s = pa.weekly_sample(p, pd.DataFrame({"F0": [True, False, False, True]}, p.close.index[first]), starts(p))
    assert s.entries["F0"].to_list() == [False, True, False, False]  # the last signal has no week after it
    np.testing.assert_allclose(s.returns["F0"], [105 / 100 - 1, 110 / 105 - 1, 115 / 110 - 1, np.nan])
    assert s.ends.iloc[1] == p.close.index[10] and s.joined and s.lags == 0
    late = pa.weekly_sample(p, s.entries, starts(p), at_close=True)
    assert late.returns["F0"].iloc[1] == pytest.approx(110.5 / 105.5 - 1)


def test_signals_can_come_from_other_prices():
    p, chart = random_prices(), random_prices(seed=5)
    mixed, own = pa.samples(p, starts(p), seen=chart), pa.samples(chart, starts(p))
    plain = pa.samples(p, starts(p))
    for name in pa.RULES:
        assert mixed[name].entries.equals(own[name].entries) and mixed[name].returns.equals(plain[name].returns)
    assert list(plain) == list(pa.RULES) and [s.joined for s in plain.values()] == [True, False, False]


# --- excess return and costs


def sample(entries, returns, joined=False, lags=0, start="2003-01-01", hold=1):
    entries = np.asarray(entries, dtype=bool)
    entries = entries.reshape(len(entries), -1)
    index = pd.date_range(start, periods=len(entries))
    names = [f"F{i}" for i in range(entries.shape[1])]
    returns = pd.DataFrame(np.reshape(returns, entries.shape), index, names, dtype=float)
    ends = pd.Series(index, index=index).shift(-hold)
    return pa.Sample(pd.DataFrame(entries, index, names), returns, ends, lags, joined)


ALWAYS = ("2003-01-01", "2020-12-31")


def test_excess_is_measured_against_all_days_of_the_same_fund():
    """Fund 0 earns 1 on average, fund 1 earns 10; days with a signal belong to the average."""
    returns = np.column_stack([[0.0, 3.0, 0.0, 1.0], [10.0, 10.0, 14.0, 6.0]])
    s = sample([[0, 0], [1, 0], [0, 1], [0, 0]], returns, hold=0)
    e = pa.estimate(s, ALWAYS, cost=0.5)
    assert e.n == e.positions == 2 and e.gross == pytest.approx(((3 - 1) + (14 - 10)) / 2)
    assert e.cost == 0.5 and e.net == pytest.approx(2.5) and pa.net_excess(s, [ALWAYS], 0.5) == pytest.approx(2.5)


def test_the_excess_is_the_share_of_quiet_weeks_times_the_difference():
    """With a signal in 59% of the weeks only 41% of the difference is left."""
    rng = np.random.default_rng(1)
    entries = np.arange(100) % 100 < 59
    e = pa.estimate(sample(entries, rng.normal(entries * 0.01, 0.02), hold=0), ALWAYS)
    assert e.gross == pytest.approx(0.41 * e.against_rest)


def test_weeks_in_a_row_pay_once():
    """Held weeks 1, 2, 3 and 6; week 9 has no price."""
    held = np.zeros((10, 2), dtype=bool)
    held[[1, 2, 3, 6, 9], 0] = True
    returns = np.zeros((10, 2))
    returns[9, 0] = np.nan
    assert (e := pa.estimate(sample(held, returns, joined=True, hold=0), ALWAYS, 0.002)).positions == 2
    assert e.n == 4 and e.cost == pytest.approx(0.002 * 2 / 4) and e.net == pytest.approx(-0.001)
    assert pa.estimate(sample(held, returns, joined=False, hold=0), ALWAYS, 0.002).cost == pytest.approx(0.002)
    returns[2, 0] = np.nan  # closed before the gap and opened again after it
    e = pa.estimate(sample(held, returns, joined=True, hold=0), ALWAYS, 0.002)
    assert e.positions == 3 and e.n == 3


def test_break_even_cost():
    """At the break-even cost nothing is left."""
    held = np.array([1, 1, 0, 1, 0, 0, 1, 1, 1, 0], dtype=bool)
    returns = np.where(held, 0.01, -0.01) + np.arange(10) / 1000
    s = sample(held, returns, joined=True, hold=0)
    e = pa.estimate(s, ALWAYS)
    assert e.break_even > 0 and pa.net_excess(s, [ALWAYS], e.break_even) == pytest.approx(0, abs=1e-15)


def test_a_trade_counts_only_if_it_starts_and_ends_in_the_period():
    held, returns = np.ones(10, dtype=bool), np.arange(10.0)
    s = sample(held, returns, hold=2, start="2006-12-24")  # 24 December to 2 January
    e = pa.estimate(s, ("2000-01-01", "2006-12-31"), cost=0)
    assert e.n == 6  # the 24th to the 29th; the trade of the 29th ends on the 31st
    entries, excess = pa.excess_returns(s, [("2000-01-01", "2006-12-31")])
    np.testing.assert_allclose(excess[:6, 0], np.arange(6) - 2.5)
    assert np.isnan(excess[6:]).all() and len(entries) == 8
    # both years without the trades that cross the new year
    both = [("2000-01-01", "2006-12-31"), ("2007-01-01", "2013-12-31")]
    entries, excess = pa.excess_returns(s, both)
    assert np.isfinite(excess).sum() == 6 and len(entries) == 10


def test_nothing_outside_the_period_matters():
    p = random_prices(days=1000)
    period = ("2001-01-01", "2002-06-30")
    for s in pa.samples(p, starts(p)).values():
        outside = (s.entries.index < period[0]) | (s.entries.index > period[1])
        entries, returns = s.entries.copy(), s.returns.copy()
        entries[outside], returns[outside] = True, 5.0
        a, b = pa.estimate(s, period), pa.estimate(dataclasses.replace(s, entries=entries, returns=returns), period)
        assert (a.gross, a.error, a.n, a.positions) == (b.gross, b.error, b.n, b.positions)
        np.testing.assert_array_equal(a.shifted, b.shifted)
        assert (np.diff(a.shifted) >= 0).all()  # the p-values need them in order
        assert len(a.shifted) == ((s.entries.index >= period[0]) & (s.entries.index <= period[1])).sum() - 1


def test_no_trade_gives_no_estimate():
    s = sample(np.zeros(5, dtype=bool), np.ones(5))
    assert pa.estimate(s, ALWAYS) is None and math.isnan(pa.net_excess(s, [ALWAYS]))


# --- the shift test


def by_definition(entries, excess, lags, k):
    """Move, average, add up the funds of each day, then Newey-West with written-out weights.

    A day adds the deviations of its trades, less what it adds to the mean of ordinary days of each fund, times the
    number of trades of that fund.
    """
    moved = np.roll(entries, k, axis=0) & np.isfinite(excess)
    n = moved.sum()
    mean = excess[moved].mean()
    daily = np.where(moved, np.nan_to_num(excess) - mean, 0).sum(axis=1)
    for fund in range(excess.shape[1]):
        daily = daily - np.nan_to_num(excess[:, fund]) / np.isfinite(excess[:, fund]).sum() * moved[:, fund].sum()
    total = 0.0
    for a in range(len(daily)):
        for b in range(len(daily)):
            if abs(a - b) <= lags:
                total += (1 - abs(a - b) / (lags + 1)) * daily[a] * daily[b]
    return mean, math.sqrt(total) / n


@pytest.mark.parametrize("lags", [0, 1, 5])
def test_shifted_statistics_by_definition(lags):
    rng = np.random.default_rng(lags)
    entries, excess = rng.random((40, 3)) < 0.2, rng.normal(size=(40, 3))
    excess[:8, 1] = excess[35:, :] = np.nan  # a fund that starts later, and trades that would end too late
    excess -= np.nanmean(excess, axis=0)
    shifts = [0, 1, 7, 39]
    means, errors = pa.shifted_statistics(entries, excess, lags, shifts)
    for i, k in enumerate(shifts):
        np.testing.assert_allclose((means[i], errors[i]), by_definition(entries, excess, lags, k))


def test_results_do_not_depend_on_the_size_of_the_parts():
    rng = np.random.default_rng(3)
    entries, excess = rng.random((3000, 2)) < 0.3, rng.normal(size=(3000, 2))
    whole = pa.shifted_statistics(entries, excess, 3, range(3000))
    for k in (0, 1100, 1700, 2999):
        one = pa.shifted_statistics(entries, excess, 3, [k])
        np.testing.assert_allclose((whole[0][k], whole[1][k]), (one[0][0], one[1][0]))


def test_the_error_is_right_when_signals_come_on_calm_days():
    """Half of the days are calm and have the signal. Most of the uncertainty lies in the other, volatile half."""
    rng = np.random.default_rng(6)
    calm = np.arange(600) % 2 == 0
    results = []
    for _ in range(400):
        excess = np.where(calm, 0.5, 2.0) * rng.normal(size=600)
        results.append(pa.shifted_statistics(calm[:, None], (excess - excess.mean())[:, None], 0, [0]))
    means, errors = np.array(results)[:, :, 0].T
    assert errors.mean() == pytest.approx(means.std(), rel=0.12)


def test_funds_that_move_together_are_not_independent():
    """Ten copies of one fund say as much as one, ten independent funds much more."""
    rng = np.random.default_rng(4)
    entries, excess = rng.random((500, 1)) < 0.3, rng.normal(size=(500, 1))
    one = pa.shifted_statistics(entries, excess, 2, [0, 11, 50])
    ten = pa.shifted_statistics(np.tile(entries, 10), np.tile(excess, 10), 2, [0, 11, 50])
    np.testing.assert_allclose(one, ten)
    apart = pa.shifted_statistics(rng.random((500, 10)) < 0.3, rng.normal(size=(500, 10)), 2, [0])
    assert apart[1][0] < 0.5 * one[1][0]


def estimate_with(gross=0.01, cost=0.002, error=0.002, shifted=None):
    shifted = np.arange(1, 100) / 25 if shifted is None else shifted  # 0.04 to 3.96
    return pa.Estimate(100, 100, gross, cost, error, np.asarray(shifted, dtype=float), 0.0)


def test_p_value_formula():
    """One plus the shifts with a t of at least this size, by one plus all shifts."""
    e = estimate_with(shifted=[0.5, 1.0, 2.0, 4.0])
    for value, larger in ((0.008, 1), (-0.004, 2), (0.0039, 2), (0.0019, 3), (0.009, 0), (0.0, 4)):
        assert e.p(value) == pytest.approx((1 + larger) / 5)


def test_costs_are_taken_from_the_real_result_only():
    e = estimate_with(gross=0.006, cost=0.002)  # t is 3 before and 2 after costs
    assert e.p_gross == pytest.approx(26 / 100) and e.p_yes == pytest.approx(51 / 100)
    s = sample(np.arange(200) % 7 == 0, np.random.default_rng(2).normal(size=200), hold=0)
    cheap, dear = pa.estimate(s, ALWAYS, 0.0), pa.estimate(s, ALWAYS, 0.5)
    np.testing.assert_array_equal(cheap.shifted, dear.shifted)
    assert cheap.error == dear.error and cheap.gross == dear.gross and dear.net == pytest.approx(cheap.net - 0.5)


def test_a_loss_after_costs_is_never_a_finding_for_yes():
    assert estimate_with(gross=0.001, cost=0.02).p_yes == 1.0 and estimate_with(gross=0.002, cost=0.002).p_yes == 1.0
    assert estimate_with(gross=0.001, cost=0.02).p_gross == pytest.approx(estimate_with(gross=0.001).p_gross)


def test_interval_holds_the_values_that_are_not_rejected():
    e = estimate_with(shifted=np.sort(np.random.default_rng(0).exponential(size=999)))
    assert e.p(e.half_width * 0.9999) > 0.05 and e.p(e.half_width * 1.0001) == pytest.approx(0.05)
    assert estimate_with(shifted=[1.0, 2.0]).half_width == math.inf


def test_the_test_finds_a_real_advantage_and_not_an_absent_one():
    rng = np.random.default_rng(8)
    entries = rng.random((1500, 4)) < 0.05
    noise = rng.normal(0, 0.01, (1500, 4))
    assert pa.estimate(sample(entries, noise, hold=0), ALWAYS).p_gross > 0.05
    assert pa.estimate(sample(entries, noise + 0.005 * entries, hold=0), ALWAYS).p_yes < 0.01
    assert pa.estimate(sample(entries, noise - 0.005 * entries, hold=0), ALWAYS).p_gross < 0.01


# --- the decision


def decision(monkeypatch, estimates, without=(0.001, 0.001, 0.001), level=0.05):
    left = {frozenset(s for s in pa.SUBPERIODS if s != out): w for out, w in zip(pa.SUBPERIODS, without, strict=True)}
    monkeypatch.setattr(pa, "net_excess", lambda sample, periods, cost=pa.COST: left[frozenset(periods)])
    main = dict(zip(pa.RULES, estimates, strict=True))
    return {k[:2]: v for k, v in pa.decide(dict.fromkeys(pa.RULES), main, level).items()}


GOOD = estimate_with(gross=0.012, cost=0.002, error=0.002)  # beyond all shifts, p = 0.01
FLAT = estimate_with(gross=0.0001, cost=0.002, error=0.002)
BAD = estimate_with(gross=-0.012, cost=0.002, error=0.002)


def test_answers(monkeypatch):
    out = decision(monkeypatch, [GOOD, FLAT, BAD])
    assert [out[k].answer for k in ("K1", "K2", "K3")] == ["yes", "no evidence", "negative"]
    assert out["K1"].p_yes == pytest.approx(0.03) and out["K3"].p_gross == pytest.approx(0.03)
    assert out["K2"].p_yes == out["K3"].p_yes == 1.0


@pytest.mark.parametrize("without", [(-0.001, 1, 1), (1, 0.0, 1), (1, 1, -0.001)])
def test_yes_must_survive_without_any_one_subperiod(monkeypatch, without):
    out = decision(monkeypatch, [GOOD, FLAT, FLAT], without)
    assert out["K1"].answer == "no evidence" and out["K1"].without == without


def test_the_level_applies_after_holm(monkeypatch):
    assert decision(monkeypatch, [GOOD, FLAT, FLAT], level=0.031)["K1"].answer == "yes"
    assert decision(monkeypatch, [GOOD, FLAT, FLAT], level=0.03)["K1"].answer == "no evidence"
    assert decision(monkeypatch, [FLAT, FLAT, BAD], level=0.03)["K3"].answer == "no evidence"


def test_costs_alone_make_no_rule_significantly_worse(monkeypatch):
    better = estimate_with(gross=0.012, cost=0.05, error=0.002)  # surely better than ordinary days, but too dear
    assert decision(monkeypatch, [better, better, better])["K1"].answer == "no evidence"
    dear = estimate_with(gross=-0.0001, cost=0.05, error=0.002)
    out = decision(monkeypatch, [dear, dear, GOOD])
    assert out["K1"].answer == "no evidence" and out["K3"].p_yes == pytest.approx(0.03)  # and they help nobody else


def test_what_was_fixed():
    """The list, the periods and the settings of the approved design."""
    assert len(pa.FUNDS) == 25 and sorted(f for g in pa.GROUPS.values() for f in g) == sorted(pa.FUNDS)
    assert {start: sum(s == start for s in pa.FUNDS.values()) for start in set(pa.FUNDS.values())} == {
        "2000-01-01": 18, "2002-01-01": 3, "2004-01-01": 3, "2006-01-01": 1
    }  # fmt: skip
    assert (pa.SWEEP_DAYS, pa.BREAKOUT_DAYS, pa.HOLD, pa.COST) == (20, 60, 10, 0.002) and 0 < pa.LEVEL <= 0.05
    assert pa.DECISION == (pa.SUBPERIODS[0][0], pa.SUBPERIODS[-1][1]) == ("2000-01-01", "2020-12-31")


# --- the invented funds


@pytest.fixture(scope="module")
def world():
    return sim.invent(np.random.default_rng(1), sim.WORLDS["normal"], sim._calendar())


def test_invented_prices_are_possible(world):
    assert (world.high >= world.close).all(axis=None) and (world.high >= world.open).all(axis=None)
    assert (world.low <= world.close).all(axis=None) and (world.low <= world.open).all(axis=None)
    vol = world.close.pct_change().std() * 252**0.5
    assert vol["XLK"] == pytest.approx(0.2, abs=0.04) and vol["TLT"] == pytest.approx(0.085, abs=0.03)
    correlation = world.close.pct_change().corr()
    assert correlation.loc["XLB", "XLK"] > 0.5 and correlation.loc["XLB", "TLT"] < 0
    returns = world.close.pct_change().iloc[1:]
    size = returns.abs().rolling(10).mean()
    assert returns["XLK"].corr(size["XLK"].shift(-10)) < -0.03  # more volatile after losses


def test_nobody_can_forecast_the_invented_returns():
    """On average over many short histories a day after a loss earns as much as a day after a gain."""
    calendar = pd.bdate_range("2000-01-03", periods=300)
    ahead = {True: [], False: []}
    for seed in range(60):
        r = sim.invent(np.random.default_rng([seed, 77]), sim.WORLDS["normal"], calendar).close.pct_change().iloc[1:]
        market = r.iloc[:, :18].mean(axis=1)
        for down in ahead:
            ahead[down].append(market.shift(-1)[(market < 0) == down].mean())
    gap = np.array(ahead[True]) - np.array(ahead[False])
    assert abs(gap.mean()) < 3 * gap.std() / len(gap) ** 0.5
    everything = np.concatenate([ahead[True], ahead[False]])
    assert everything.mean() == pytest.approx(sim.DRIFT, abs=3 * everything.std() / len(everything) ** 0.5)


def test_the_advantage_reaches_the_trades_in_full(world):
    calendar = world.close.index
    for name, s in pa.samples(world).items():
        days = 5 if s.joined else pa.HOLD
        better = sim.with_advantage(world, sim.held_days(s, calendar), 0.01 / days)
        make = pa.weekly_sample if s.joined else pa.daily_sample
        fresh = make(better, s.entries, pa.FUNDS)
        gain = np.log1p(fresh.returns) - np.log1p(s.returns)
        held = s.entries.to_numpy() & s.returns.notna().to_numpy()
        np.testing.assert_allclose(gain.to_numpy()[held], 0.01, atol=1e-9, err_msg=name)


def test_level_of_the_simulation():
    """At most 5% of the histories of every world may lie below it."""
    even = np.arange(1, 1001) / 1000
    assert sim.strict_level({"a": even}) == 0.05
    assert sim.strict_level({"a": even, "b": even / 2}) == 0.025
    assert sim.strict_level({"a": np.minimum(even * 3, 1)}) == 0.05  # never easier
    assert (even / 2 < 0.025).mean() <= 0.05


def test_detectable_effect():
    assert sim.detectable([0.2, 0.6, 1.0], [1.0, 2.0, 4.0]) == pytest.approx(3.0)
    assert sim.detectable([0.9], [1.0]) == 1.0 and math.isnan(sim.detectable([0.1, 0.7], [1.0, 2.0]))


def test_smallest_p():
    np.testing.assert_allclose(sim.smallest_p(np.array([[0.01, 0.5, 0.9], [0.5, 0.6, 0.7]])), [0.03, 1.0])


def test_the_simulation_prints_both_parts(monkeypatch, capsys):
    rows = np.array([[0.04, 0.5, 0.01, 1.0, 1.0, 0.012, -0.001, 0.0, 0.002], [0.9, 0.5, 0.6, 1.0, 1.0, 1.0, 1, 1, 1]])

    borders = np.array([[0.01, 0.5, 0.9, 0, 0, 0, 0.001, 0, 0], [0.01, 0.01, 0.9, 0, 1, 0, 0.003, 0, 0]])
    asked = []

    class Pool:
        def __init__(self, jobs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def map(self, function, seeds, chunksize):
            if function.func is sim.null_run:
                asked.append((seeds[0], len(seeds)))
                return [rows[seed % 2] for seed in seeds]
            if function.func is sim.border_run or function.func == sim.border_run:
                asked.append((seeds[0], len(seeds)))
                return [borders[seed % 2] for seed in seeds]
            assert function.keywords == {"level": pa.LEVEL}
            steps = [i % 6 for i in range(18)]
            return [[(float(k > 2), 0.01 * k, 0.02 * k, 0.03 * k) for k in steps] for _ in seeds]

    monkeypatch.setattr(sim, "ProcessPoolExecutor", Pool)
    sim.main(["--part", "alarms", "--runs", "4"])
    said = capsys.readouterr().out
    # Holm-corrected the smallest p are 0.03 before and 0.036 after costs, so with the new level of 0.03 none is left
    assert said.count("| 4 | 50.0% (50.0%), 0.0% (0.0%), 50.0% (0.0%) | 50.00% (15.00% to 85.00%) | 50.00%") == 3
    assert said.count("| 4 | 0.0% (0.0%), 0.0% (0.0%), 50.0% (0.0%) | 0.00% (0.00% to 48.99%) | 0.00%") == 3
    assert "level: 0.03\n" in said and "p < 0.05" in said and "p < 0.03" in said
    assert asked == [(0, 4)] * 3 + [(sim.CHECK_SEED, 4)] * 3
    sim.main(["--part", "power", "--power-runs", "2"])
    said = capsys.readouterr().out
    assert said.count("probability: 2.80% before costs, 5.60% after costs, 8.4% per fund and year") == 3
    assert "K2 sweep of the low | 0.40% | 0.0% | 0.00%" in said and "level" not in said
    asked.clear()
    sim.main(["--part", "border", "--runs", "4"])
    said = capsys.readouterr().out
    line = "| 4 | 100.0%, 50.0%, 0.0% | 100.00% (51.01% to 100.00%) | 50.00% (15.00% to 85.00%) | +0.200%, +0.000%"
    assert said.count(line) == 3 and f"level {pa.LEVEL:g}" in said and asked == [(sim.BORDER_SEED, 4)] * 3
    assert "against" not in said and "put in" not in said


def test_the_advantage_at_the_border_pays_the_costs_and_no_more(monkeypatch):
    monkeypatch.setattr(sim, "SHIFTS", 99)
    r = np.array(sim.border_run(5, "normal", 0.05))
    assert len(r) == 9 and all(0 < p <= 1 for p in r[:3]) and set(r[3:6]) <= {0.0, 1.0}
    # so the result after costs is that of the same history without any advantage and without costs
    np.testing.assert_allclose(r[6:], sim.null_run(5, "normal")[6:], atol=2e-5)
    # and the answers follow the level
    monkeypatch.setattr(sim.pa, "decide", lambda s, e, level: {n: pa.Verdict("yes", 0, level, ()) for n in e})
    assert sim.border_run(5, "normal", 0.05)[3:6] == [1.0, 1.0, 1.0]


def test_trades_in_a_year():
    """24 trades in 756 days, or weeks, of both funds together; days without a price do not count."""
    entries = np.zeros((504, 2), dtype=bool)
    entries[:160:10, 0] = entries[:80:10, 1] = True
    returns = np.random.default_rng(2).normal(size=(504, 2))
    returns[252:, 1] = np.nan
    assert pa.estimate(sample(entries, returns, hold=0), ALWAYS).per_year == pytest.approx(24 / 3)
    assert pa.estimate(sample(entries, returns, joined=True, hold=0), ALWAYS).per_year == pytest.approx(24 / 756 * 52)


def test_one_run_of_the_simulation(monkeypatch):
    monkeypatch.setattr(sim, "SHIFTS", 399)
    monkeypatch.setattr(sim, "ADVANTAGES", {K1: (0.0, 0.02), K2: (0.05,), K3: (0.05,)})
    p = sim.null_run(3, "normal")
    assert len(p) == 9 and all(0 < x <= 1 for x in p[:6])
    assert all(yes >= gross for gross, yes in zip(p[:3], p[3:6], strict=True)) and p[:3] != p[3:6]
    assert all(yes == 1 for yes, gross in zip(p[3:6], p[6:], strict=True) if gross < 0)
    none, k1, k2, k3 = sim.power_run(3, 0.05)
    assert none[0] == 0 and [r[0] for r in (k1, k2, k3)] == [1, 1, 1]
    # more than half of all weeks have a K1 signal, so more than half of its advantage is in the ordinary weeks too
    assert 0.3 * 0.02 < k1[1] < 0.6 * 0.02 and k2[1] == pytest.approx(0.04, abs=0.01)
    assert k2[1] - k2[2] == pytest.approx(pa.COST)
    # K1 holds a fund in about 30 weeks of a year, K2 and K3 come a few times
    assert none[3] / none[2] == pytest.approx(k1[3] / k1[2])  # the trades do not depend on the advantage
    assert 26 < k1[3] / k1[2] < 36 and 1 < k2[3] / k2[2] < 8 and 1 < k3[3] / k3[2] < 8
