"""Every indicator against a small example worked out by hand, or a rule that must always hold."""

import numpy as np
import pandas as pd
import pytest

from quantdesk import indicators

# four days; the typical prices are 10, 12, 11 and 14
BARS = pd.DataFrame(
    {
        "open": [10.0, 11.0, 12.0, 11.0],
        "high": [11.0, 14.0, 13.0, 16.0],
        "low": [9.0, 10.0, 9.0, 11.0],
        "close": [10.0, 12.0, 11.0, 15.0],
        "volume": [100.0, 200.0, 300.0, 400.0],
    },
    pd.bdate_range("2024-01-01", periods=4),
)


def test_zscore_by_hand():
    """1, 2, 3: mean 2, sample deviation 1."""
    assert indicators.zscore(pd.Series([50.0, 1.0, 2.0, 3.0]), 3).iloc[-1] == pytest.approx(1.0)


def test_percent_b_is_a_rescaled_zscore(prices):
    """z = -2, 0 and +2 are the lower band (0), the middle (0.5) and the upper band (1)."""
    c = prices["close"]
    both = pd.DataFrame({"z": indicators.zscore(c), "b": indicators.bollinger_pctb(c)}).dropna()
    assert both["b"].to_numpy() == pytest.approx((both["z"] / 4 + 0.5).to_numpy())


def test_stochastic_by_hand():
    """Last three days: low 9, high 16, close 15."""
    assert indicators.stochastic_k(BARS, 3).iloc[-1] == pytest.approx(100 * 6 / 7)


def test_typical_price_by_hand():
    assert indicators.typical_price(BARS).to_list() == pytest.approx([10, 12, 11, 14])


def test_money_flow_index_by_hand():
    """Flow 12 * 200 and 14 * 400 on rising days, 11 * 300 on the falling day."""
    up, down = 12 * 200 + 14 * 400, 11 * 300
    assert indicators.mfi(BARS, 3).iloc[-1] == pytest.approx(100 * up / (up + down))


def test_on_balance_volume_by_hand():
    assert indicators.obv(BARS).to_list() == [0, 200, -100, 300]


def test_up_down_volume_by_hand():
    assert indicators.up_down_volume_ratio(BARS, 3).iloc[-1] == pytest.approx((200 + 400) / 300)


def test_true_range_includes_the_overnight_gap():
    """Day 2: high - low is 1, but the high is 6 above the previous close; day 3: low 5 below it."""
    df = pd.DataFrame({"high": [10.0, 16.0, 12.0], "low": [9.0, 15.0, 11.0], "close": [10.0, 16.0, 11.5]})
    assert indicators.atr(df, 2).iloc[-1] == pytest.approx((6 + 5) / 2)


def test_vwap_by_hand():
    assert indicators.vwap(BARS) == pytest.approx((1000 + 2400 + 3300 + 5600) / 1000)
    assert indicators.vwap(BARS, start=BARS.index[2]) == pytest.approx((3300 + 5600) / 700)


def test_volume_profile_by_hand():
    """Buckets of width 3 from 9: typical prices 10 and 11, then 12 and 14."""
    profile = indicators.volume_profile(BARS, bin_width=3)
    assert profile.to_dict() == pytest.approx({9: 0.4, 12: 0.6})


@pytest.mark.parametrize("width, first", [(1, 10), (2, 10), (0.1, 0.1), (0.05, 0.25)])
def test_price_on_an_edge_opens_its_own_bucket(width, first):
    """Prices exactly on the edges, the highest one included: one bucket each, labelled with the price."""
    price = first + width * np.arange(5)
    df = pd.DataFrame({"high": price, "low": price, "close": price, "volume": [10.0, 20.0, 30.0, 40.0, 100.0]})
    profile = indicators.volume_profile(df, bin_width=width)
    assert profile.index.to_numpy() == pytest.approx(price)
    assert profile.to_list() == pytest.approx([0.05, 0.10, 0.15, 0.20, 0.50])


def test_extremes(prices):
    """Prices that only rise or fall reach the ends of the bounded indicators."""
    n = 40
    up = pd.DataFrame({"close": np.arange(10.0, 10 + n), "volume": 1.0})
    up = up.assign(high=up["close"], low=up["close"] - 1, open=up["close"])
    down = up.iloc[::-1].reset_index(drop=True).assign(high=lambda d: d["close"] + 1, low=lambda d: d["close"])
    for frame, bounded, flow in ((up, 100, 1), (down, 0, -1)):
        assert indicators.rsi(frame["close"]).iloc[-1] == pytest.approx(bounded)
        assert indicators.mfi(frame).iloc[-1] == pytest.approx(bounded)
        assert indicators.stochastic_k(frame).iloc[-1] == pytest.approx(bounded)
        assert indicators.cmf(frame).iloc[-1] == pytest.approx(flow)
        assert np.sign(indicators.zscore(frame["close"]).iloc[-1]) == flow


def test_price_and_volume_units_do_not_matter(prices):
    """A stock split or another volume unit must not change ratios; price levels scale along."""
    scaled = prices * [3, 3, 3, 3, 10]
    a, b = indicators.snapshot(prices), indicators.snapshot(scaled)
    levels = {"close", "atr14", "sma20", "sma50", "sma200", "high", "low", "vwap_all"}
    for key in a:
        factor = 3 if key in levels else 10 if key == "obv_change20" else 1
        assert b[key] == pytest.approx(factor * a[key]), key


def test_snapshot_names_match_their_windows(prices):
    """Recomputed with numpy from the raw columns, with the window given in each name."""
    s = indicators.snapshot(prices)
    o, h, low, c, v = prices.to_numpy().T
    tp = (h + low + c) / 3
    step, prev = np.diff(c), c[:-1]
    true_range = np.maximum(h[1:], prev) - np.minimum(low[1:], prev)
    tp_up, c_up = np.diff(tp)[-14:] > 0, step[-20:] > 0
    flow, vol20 = (tp * v)[-14:], v[-20:]
    mean, sd = c[-20:].mean(), c[-20:].std(ddof=1)
    expected = {
        "close": c[-1],
        "zscore20": (c[-1] - mean) / sd,
        "pctb20": (c[-1] - mean + 2 * sd) / (4 * sd),
        "stoch14": 100 * (c[-1] - low[-14:].min()) / (h[-14:].max() - low[-14:].min()),
        "mfi14": 100 * flow[tp_up].sum() / flow.sum(),
        "cmf20": ((2 * c - h - low) / (h - low) * v)[-20:].sum() / vol20.sum(),
        "updown_vol20": vol20[c_up].sum() / vol20[~c_up].sum(),
        "obv_change20": vol20[c_up].sum() - vol20[~c_up].sum(),
        "atr14": true_range[-14:].mean(),
        "sma20": mean,
        "sma50": c[-50:].mean(),
        "sma200": c[-200:].mean(),
        "high": h.max(),
        "low": low.min(),
        "vwap_all": (tp * v).sum() / v.sum(),
        "volume_share_above_price": v[tp > c[-1]].sum() / v.sum(),
    }
    gain, loss, rsi = max(step[0], 0), max(-step[0], 0), []
    for d in step[1:]:  # Wilder's smoothing
        gain, loss = gain + (max(d, 0) - gain) / 14, loss + (max(-d, 0) - loss) / 14
        rsi.append(100 * gain / (gain + loss))
    first = 100.0 if step[0] > 0 else 0.0
    expected["rsi14"] = rsi[-1]
    expected["rsi_percentile"] = np.mean(np.array([first, *rsi]) < rsi[-1])
    assert s == pytest.approx(expected)


def test_short_history_gives_nan_only_for_long_windows(prices):
    s = indicators.snapshot(prices.iloc[-30:])
    assert {k for k, v in s.items() if np.isnan(v)} == {"sma50", "sma200"}
    assert np.isfinite(indicators.snapshot(prices.iloc[-22:])["obv_change20"])


def test_default_volume_profile_has_about_25_buckets(prices):
    profile = indicators.volume_profile(prices)
    assert 25 <= len(profile) <= 27
    assert (np.diff(profile.index) > 0).all() and profile.sum() == pytest.approx(1)


def test_unchanged_days_are_neither_buying_nor_selling():
    """Changes up, flat, down with volumes 200, 300, 400: the flat day must not count on either side."""
    df = pd.DataFrame({"close": [10.0, 11.0, 11.0, 10.0], "volume": [100.0, 200.0, 300.0, 400.0]})
    df = df.assign(open=df["close"], high=df["close"], low=df["close"])
    assert indicators.up_down_volume_ratio(df, 3).iloc[-1] == pytest.approx(200 / 400)
    assert indicators.mfi(df, 3).iloc[-1] == pytest.approx(100 * 2200 / (2200 + 4000))
    assert indicators.obv(df).to_list() == [0, 200, 200, -200]


@pytest.mark.parametrize("name", ["high", "low", "close", "volume"])
def test_volume_profile_names_the_day_with_a_missing_value(name):
    gap = BARS.copy()
    gap.iloc[[2, 3], gap.columns.get_loc(name)] = np.nan
    with pytest.raises(ValueError, match="missing on 2 days, first on 2024-01-03"):
        indicators.volume_profile(gap)
