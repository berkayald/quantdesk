import sys
from datetime import date, datetime, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from quantdesk import cli
from quantdesk import forecast_data as fd
from quantdesk import forecast_report as fr
from quantdesk import forecast_sim as sim
from quantdesk.evaluation import Comparison

CALENDAR = pd.bdate_range("2007-01-01", "2026-12-23", name="date")


# --- reading the files ---


def test_parse_us_and_iso_dates():
    us = fd.parse("DATE,OPEN,CLOSE\n01/02/1990,1,17.24\n01/03/1990,1,18.19\n", ("close",))
    iso = fd.parse("Date,Close\n1990-01-03 00:00:00,18.19\n1990-01-02 00:00:00,17.24\n", ("close",))
    assert us["close"].tolist() == iso["close"].tolist() == [17.24, 18.19]
    assert list(us.index) == list(iso.index) == [pd.Timestamp("1990-01-02"), pd.Timestamp("1990-01-03")]


def test_parse_rules():
    text = "Date,Close\n2020-01-02,1\n2020-01-02,1\n2020-01-03,\n2020-01-06,3\n"
    assert len(fd.parse(text, ("close",))) == 3
    assert np.isnan(fd.parse(text, ("close",))["close"].iloc[1])
    assert fd.parse(text, ("close",), today=date(2020, 1, 6)).index[-1] == pd.Timestamp("2020-01-03")
    with pytest.raises(ValueError, match="two different values for 2020-01-02"):
        fd.parse(text + "2020-01-02,9\n", ("close",))
    assert np.isnan(fd.parse(text + "2020-01-07,.\n", ("close",))["close"].iloc[-1])  # a dot for a missing value
    with pytest.raises(ValueError, match="no rows"):
        fd.parse(text, ("close",), today=date(2020, 1, 2))
    with pytest.raises(ValueError, match="no column high"):
        fd.parse(text, ("high", "close"))
    with pytest.raises(ValueError, match="no rows"):
        fd.parse("Date,Close\n", ("close",))


def fake_files(n=2600, noise=0.0, seed=3):
    """Texts as the sources would send them. With ``noise`` the VIX is a poor forecast."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2017-01-02", periods=n)
    x = sim._ar1(rng, n, 0.98, 0.9)
    sd = np.sqrt(sim.LEVEL * np.exp(x))
    ret = sd * rng.standard_normal(n)
    close = 1000 * np.exp(np.cumsum(ret))
    step = 0.98 ** np.arange(1, 22)
    vix = 100 * np.sqrt(sim.LEVEL * 252 * np.exp(np.outer(x, step) + 0.405 * (1 - step**2)).mean(axis=1))
    vix *= np.exp(sim._ar1(rng, n, 0.98, noise) / 2) if noise else 1
    top, bottom = np.maximum(close, close * np.exp(-ret)), np.minimum(close, close * np.exp(-ret))
    us = dates.strftime("%m/%d/%Y")
    tables = {
        "sp500": {"Date": dates, "High": top * np.exp(sd / 3), "Low": bottom * np.exp(-sd / 3), "Close": close},
        "vix": {"DATE": us, "OPEN": vix, "HIGH": vix, "LOW": vix, "CLOSE": vix},
        "cndr": {"DATE": us, "CNDR": 100 * np.exp(np.cumsum(rng.normal(2e-4, 0.004, n)))},
        "tbill": {"Date": dates, "Close": 3.0},
        "check": {"Date": dates, "Close": close},
    }
    return {fd.SOURCES[name][1]: pd.DataFrame(t).to_csv(index=False) for name, t in tables.items()}


def test_load_downloads_once(tmp_path):
    texts, asked = fake_files(100), []

    def download(source):
        asked.append(source)
        return texts[source]

    first, notes = fd.load(tmp_path, download=download)
    assert set(first) == set(fd.SOURCES) and len(asked) == 5
    assert "GSPC.csv: 100 days, 2017-01-02 to 2017-05-19, sha256 " in notes["sp500"]
    second, again = fd.load(tmp_path, download=download)
    assert len(asked) == 5 and again == notes
    pd.testing.assert_frame_equal(first["vix"], second["vix"])
    fd.load(tmp_path, refresh=True, download=download)
    assert len(asked) == 10


def test_an_unfinished_day_never_enters_the_file(tmp_path):
    """Download at 10:00 in New York, read again days later: the half-finished day must not come back."""
    texts = fake_files(100)  # the last day is Friday, 2017-05-19
    morning = datetime(2017, 5, 19, 14, 0, tzinfo=timezone.utc)
    first, notes = fd.load(tmp_path, download=lambda s: texts[s], now=morning)
    later, again = fd.load(tmp_path, download=None, now=datetime(2017, 6, 1, tzinfo=timezone.utc))
    assert notes == again
    for name in fd.SOURCES:
        assert first[name].index[-1] == pd.Timestamp("2017-05-18")
        pd.testing.assert_frame_equal(first[name], later[name])
    june = datetime(2017, 6, 1, tzinfo=timezone.utc)
    full, _ = fd.load(tmp_path, refresh=True, download=lambda s: texts[s], now=june)
    assert full["vix"].index[-1] == pd.Timestamp("2017-05-19")


def test_today_is_the_day_in_new_york(tmp_path):
    texts = fake_files(100)
    night = datetime(2017, 5, 19, 3, 0, tzinfo=timezone.utc)  # still the 18th in New York, noon in Tokyo
    series, _ = fd.load(tmp_path, download=lambda s: texts[s], now=night)
    assert series["sp500"].index[-1] == pd.Timestamp("2017-05-17")


def test_yahoo_download(monkeypatch):
    asked = {}

    def download(ticker, **options):
        asked.update(options, ticker=ticker)
        columns = pd.MultiIndex.from_product([["Close", "High", "Low"], [ticker]])
        return pd.DataFrame([[2.0, 3.0, 1.0]], index=pd.DatetimeIndex(["2020-01-02"]), columns=columns)

    monkeypatch.setitem(sys.modules, "yfinance", SimpleNamespace(download=download))
    got = fd.parse(fd._download("yahoo:^GSPC"), ("high", "low", "close"))
    assert got.iloc[0].tolist() == [3.0, 1.0, 2.0]
    assert asked["ticker"] == "^GSPC" and asked["auto_adjust"] is False and asked["start"] == "1990-01-01"


@pytest.mark.parametrize("name", ["sp500", "cndr", "tbill"])
def test_a_needed_series_that_is_missing_is_an_error(tmp_path, name):
    texts = fake_files(100)
    del texts[fd.SOURCES[name][1]]
    with pytest.raises(ValueError, match=fd.SOURCES[name][0]):
        fd.load(tmp_path, download=lambda s: texts[s])


def test_second_source_is_optional_the_others_are_not(tmp_path):
    texts = fake_files(100)
    check, vix = fd.SOURCES["check"][1], fd.SOURCES["vix"][1]
    for bad in ("<html>blocked</html>", "", None):
        texts[check] = bad
        series, notes = fd.load(tmp_path / str(len(str(bad))), download=lambda s: texts[s])
        assert "check" not in series and notes["check"] == "SPX_stooq.csv: not available"
    fd.load(tmp_path, download=lambda s: texts[s])
    texts[vix] = "<html>blocked</html>"
    before = (tmp_path / "forecast" / "VIX_History.csv").read_bytes()
    with pytest.raises(ValueError, match="VIX_History.csv"):
        fd.load(tmp_path, refresh=True, download=lambda s: texts[s])
    assert (tmp_path / "forecast" / "VIX_History.csv").read_bytes() == before


# --- periods and the decision ---


def fake_forecasts(gain=0.0):
    """Forecasts of 0.04 each; the outcome is noise around it, and ``gain`` makes the adjusted VIX too high."""
    rng = np.random.default_rng(1)
    days = CALENDAR[CALENDAR >= "2008-01-01"]
    f = pd.DataFrame({m: np.full(len(days), 0.04) for m in fr.MODELS}, index=days)
    f["adjusted VIX"] *= np.exp(gain + rng.normal(0, 0.01, len(days)))
    f["outcome"] = 0.04 * rng.chisquare(21, len(days)) / 21
    f.loc[days[-21:], "outcome"] = np.nan
    return f


def test_periods_by_hand():
    f = fake_forecasts()
    periods = {p.name: p for p in fr.compare_periods(f, CALENDAR)}
    names = list(periods)
    whole, before, pretest, y2008, y2020, calm = periods.values()
    assert names[0] == "whole period" and whole.n == len(f) - 21
    assert (y2008.n, y2020.n) == (262, 262) and calm.n == whole.n - 524
    assert pretest.n == ((f.index >= "2023-12-21") & (f.index <= "2026-11-23")).sum()
    end_of_last = CALENDAR[CALENDAR.get_loc(pd.Timestamp("2023-12-20"))]
    assert before.n == (f.index <= CALENDAR[CALENDAR.get_loc(end_of_last) - 21]).sum()
    assert y2008.test is None and y2020.test is None and calm.test is None
    assert before.test and pretest.test
    ratio = f["outcome"][f.index.year == 2020] / 0.04
    assert y2020.loss["HAR"] == pytest.approx((ratio - np.log(ratio) - 1).mean())


@pytest.mark.parametrize(("gain", "t", "p", "calm", "expected"), [
    (0.01, 3.0, 0.003, 0.01, "yes"),
    (0.01, 3.0, 0.003, -0.01, "fragile yes"),
    (0.01, 1.5, 0.13, 0.01, "no"),
    (0.01, 2.2, 0.03, 0.01, "no"),  # past the usual limit, but not past the simulated one
    (-0.01, -3.0, 0.003, 0.01, "no"),  # significantly worse is not a yes
])  # fmt: skip
def test_the_rule_fixed_in_advance(gain, t, p, calm, expected):
    periods = [
        fr.Period("whole period", 5000, {}, Comparison(gain, t, p, 5000)),
        fr.Period("without 2008 and 2020", 4500, {"adjusted VIX": 0.3, "HAR+VIX": 0.3 - calm}, None),
    ]
    assert fr.verdict(periods, critical=2.5) == expected


def test_limit_is_at_least_the_usual_one():
    assert fr.CRITICAL_T >= 1.96
    assert fr.verdict([
        fr.Period("whole period", 5000, {}, Comparison(0.01, fr.CRITICAL_T + 0.01, 0.049, 5000)),
        fr.Period("without 2008 and 2020", 4500, {"adjusted VIX": 0.3, "HAR+VIX": 0.2}, None),
    ]) == "yes"  # fmt: skip


def test_side_results():
    f = fake_forecasts(gain=0.6)
    f["GARCH"] *= 5
    side = fr.side_comparisons(f)
    assert set(side) == {"HAR", "GARCH"} and side["HAR"][0].gain > 0 > side["GARCH"][0].gain
    noisy = fake_forecasts()
    noisy["HAR"] = 0.04 * np.exp(np.random.default_rng(2).normal(0, 0.05, len(noisy)))
    noisy["GARCH"] = 0.04 * np.exp(np.random.default_rng(3).normal(0, 0.04, len(noisy)))
    side = fr.side_comparisons(noisy)
    small, large = sorted((c.p, corrected) for c, corrected in side.values())
    assert small[1] == pytest.approx(min(1, 2 * small[0])) and large[1] == pytest.approx(max(small[1], large[0]))
    assert fr.separate_series(f) == (21, 21)
    assert fr.separate_series(f.rename(columns={"adjusted VIX": "HAR+VIX", "HAR+VIX": "adjusted VIX"})) == (0, 0)


@pytest.mark.parametrize("gain", [0.08, 0.09, 0.1, 0.11, 0.12])
def test_separate_series_by_hand(gain):
    from scipy.stats import ttest_1samp

    f = fake_forecasts(gain)
    scored = f.dropna()
    x, y = (scored["outcome"] / scored[m] for m in ("adjusted VIX", "HAR+VIX"))
    d = (x - np.log(x) - y + np.log(y)).to_numpy()
    tests = [ttest_1samp(d[k::21], 0) for k in range(21)]
    expected = (sum(t.statistic > 0 for t in tests), sum(t.statistic > 0 and t.pvalue < 0.05 for t in tests))
    assert fr.separate_series(f) == expected and 0 < expected[1] < 21


def test_side_check_uses_the_vix_of_the_day_before():
    texts = fake_files(n=1000)
    prices, vix = (fd.parse(texts[fd.SOURCES[k][1]], fd.SOURCES[k][2]) for k in ("sp500", "vix"))
    got = fr.lagged_vix(prices, vix["close"], "2020-01-01")
    shifted = fr.walk_forward(fr.build_panel(prices, vix["close"].shift(1)), "2020-01-01", garch=False)[0].dropna()
    base, new = (fr.qlike(shifted["outcome"], shifted[m]) for m in ("adjusted VIX", "HAR+VIX"))
    assert got == fr.diebold_mariano(base, new, 21, 42)


# --- CNDR ---


def test_signal_is_positive_when_the_vix_is_above_the_forecast():
    f = pd.DataFrame({"raw VIX": [0.04, 0.02], "HAR+VIX": [0.02, 0.04]})
    assert fr.gap_signal(f).tolist() == pytest.approx([np.log(2), -np.log(2)])


def test_rule_of_the_second_question():
    assert fr.predicts(fr.Slope("", 100, 0.1, 2.5, 0.01))
    assert not fr.predicts(fr.Slope("", 100, -0.1, -2.5, 0.01))
    assert not fr.predicts(fr.Slope("", 100, 0.1, 1.5, 0.13))


def test_roll_to_roll_by_hand(monkeypatch):
    """The index doubles on the day after the second roll: only the month that starts there sees it."""
    monkeypatch.setattr(fr, "_slope", lambda name, table, lags: table)
    days = pd.bdate_range("2010-01-04", "2010-06-30")
    rolls = fr.third_fridays(days)
    level = pd.Series(np.where(days > rolls[1], 200.0, 100.0), index=days)
    signal = pd.Series(np.arange(float(len(days))), index=days)
    table = fr.roll_to_roll(signal, level, level * 0, days)
    assert table["excess"].tolist() == [0, 1, 0, 0, 0]
    assert table["signal"].tolist() == [days.get_loc(r) - 1 for r in rolls[:-1]]
    paid = fr.roll_to_roll(signal, level * 0 + 1, level * 0 + 3.6, days)["excess"]
    assert paid.iloc[0] == pytest.approx(-0.0001 * (rolls[1] - rolls[0]).days)


def test_third_fridays_and_a_holiday():
    """21 March 2008 was Good Friday, so that month's roll is on Thursday."""
    calendar = pd.bdate_range("2008-01-02", "2008-06-30").drop(pd.Timestamp("2008-03-21"))
    got = [str(d.date()) for d in fr.third_fridays(calendar)]
    assert got == ["2008-01-18", "2008-02-15", "2008-03-20", "2008-04-18", "2008-05-16", "2008-06-20"]
    assert str(fr.third_fridays(pd.bdate_range("2008-01-21", "2008-02-20"))[0].date()) == "2008-02-15"


def test_cndr_return_starts_the_day_after_the_signal():
    """The index doubles on one day; only signals whose holding period contains that day may see it."""
    days = CALENDAR[:120]
    level = pd.Series(np.where(np.arange(120) >= 60, 200.0, 100.0), index=days)
    signal = pd.Series(np.arange(120.0), index=days)
    free = fr.cndr_table(signal, level, level * 0, days)["excess"]
    assert free.iloc[58] == 1.0 and free.iloc[59] == 0.0  # entry at the close of day 59, not of day 60
    assert free.iloc[38] == 1.0 and free.iloc[37] == 0.0  # exit 21 days after entry
    assert len(free) == 120 - 22
    paid = fr.cndr_table(signal, level * 0 + 100, level * 0 + 3.6, days)["excess"]
    nights = (days[22] - days[1]).days
    assert paid.iloc[0] == pytest.approx(-0.036 * nights / 360)


def test_cndr_missing_values():
    days = CALENDAR[:120]
    level, signal = pd.Series(100.0, index=days), pd.Series(1.0, index=days)
    table = fr.cndr_table(signal, level.drop(days[50]), level * 0, days)
    assert len(table) == 98 - 2 and days[49] not in table.index and days[28] not in table.index
    rate = (level * 0 + 3).drop(days[40:47])  # seven days without a rate, five of them filled
    table = fr.cndr_table(signal, level, rate, days)
    assert len(table) == 98 - 2 and set(days[[44, 45]]).isdisjoint(table.index)


def linked(slope=0.05, n=3000):
    """A CNDR whose return from t+1 on is ``slope`` times the signal, plus noise."""
    rng = np.random.default_rng(7)
    days = CALENDAR[:n]
    signal = pd.Series(sim._ar1(rng, n, 0.98, 0.3), index=days)
    daily = slope / 21 * signal.shift(2).fillna(0) + rng.normal(0, 0.001, n)
    return signal, 100 * (1 + daily).cumprod(), pd.Series(0.0, index=days), days


def test_a_real_link_is_found_and_an_absent_one_is_not():
    signal, level, rate, days = linked()
    table = fr.cndr_table(signal, level, rate, days)
    whole = fr.cndr_slopes(table, days)[0]
    assert whole.slope == pytest.approx(0.05 * (1 - 0.98**21) / (21 * 0.02), rel=0.25) and whole.p < 0.001
    assert fr.cndr_out_of_sample(table, days) > 0.1
    monthly = fr.roll_to_roll(signal, level, rate, days)
    assert monthly.slope == pytest.approx(whole.slope, rel=0.3) and 130 < monthly.n < 140
    signal, level, rate, days = linked(slope=0.0)
    table = fr.cndr_table(signal, level, rate, days)
    assert fr.cndr_slopes(table, days)[0].p > 0.05
    assert fr.cndr_out_of_sample(table, days) < 0.02


def test_slope_allows_for_42_lags():
    import statsmodels.api as sm

    signal, level, rate, days = linked()
    table = fr.cndr_table(signal, level, rate, days)
    fit = sm.OLS(table["excess"], sm.add_constant(table["signal"])).fit(
        cov_type="HAC", cov_kwds={"maxlags": 42, "use_correction": True}
    )
    assert fr.cndr_slopes(table, days)[0].t == pytest.approx(fit.tvalues["signal"])


def test_an_outcome_beyond_the_data_has_no_end():
    ends = fr._outcome_end(CALENDAR[-25:], CALENDAR, 21)
    assert ends.iloc[3] == CALENDAR[-1] and ends.iloc[4:].isna().all()


def test_cndr_periods():
    signal, level, rate, days = linked(n=len(CALENDAR))
    slopes = {s.name.split(" (")[0]: s for s in fr.cndr_slopes(fr.cndr_table(signal, level, rate, days), days)}
    assert slopes["2008"].p is None and slopes["2020"].p is None
    launch = days.searchsorted(pd.Timestamp("2015-08-03"))
    assert slopes["before the launch of CNDR"].n == launch - 22
    assert slopes["from the launch of CNDR on"].n == len(days) - 22 - launch


def test_out_of_sample_uses_only_finished_returns():
    """Each regression again with polyfit, on returns that were over by the day of the forecast."""
    signal, level, rate, days = linked(n=1500)
    table = fr.cndr_table(signal, level, rate, days)
    x, y = table["signal"].to_numpy(), table["excess"].to_numpy()
    top = bottom = 0.0
    for i in range(1260, len(x)):
        slope, constant = np.polyfit(x[: i - 21], y[: i - 21], 1)  # the last one is day i - 22
        top += (y[i] - constant - slope * x[i]) ** 2
        bottom += (y[i] - y[: i - 21].mean()) ** 2
    assert fr.cndr_out_of_sample(table, days) == pytest.approx(1 - top / bottom)


def test_second_source():
    prices = pd.DataFrame({"close": 100 * 1.001 ** np.arange(50.0)}, index=CALENDAR[:50])
    other = prices["close"].copy()
    assert fr.second_source(prices, None) is None
    assert fr.second_source(prices, other) == []
    other.iloc[20] *= 1.002
    assert fr.second_source(prices, other) == [CALENDAR[20], CALENDAR[21]]
    other.iloc[20] /= 1.0015  # now 0.05 points off
    assert fr.second_source(prices, other) == []


# --- the whole test ---


@pytest.fixture(scope="module")
def reports():
    out = {}
    for name, noise in (("vix knows all", 0.0), ("vix is noisy", 1.0)):
        texts = fake_files(noise=noise)
        if noise:
            del texts[fd.SOURCES["check"][1]]
        series = {k: fd.parse(texts[s], c) for k, (_, s, c) in fd.SOURCES.items() if s in texts}
        out[name] = fr.run(series, {"vix": "VIX_History.csv: a note"}, first="2020-01-01")
    return out


def test_report_says_no_when_the_vix_knows_all(reports):
    text = reports["vix knows all"]
    assert "**No.** There is no evidence" in text and "Yes.**" not in text
    for line in ("| before the pre-test", "| pre-test period", "| 2020 |", "- VIX of the day before in both models",
                 "- VIX_History.csv: a note", "- variance of the next 21 days is zero: 0 days",
                 "- return differs by more than 0.1 points from the second source: 0 days", "Code: ",
                 "from roll to roll"):  # fmt: skip
        assert line in text
    assert "?" not in text.replace("CNDR?", "")


def test_report_says_yes_when_past_prices_really_help(reports):
    text = reports["vix is noisy"]
    assert "**Yes.** HAR+VIX forecast better" in text
    assert "- could not be checked with a second source" in text


def test_numbers_in_the_report(monkeypatch):
    """Every number stands under the right heading. GARCH is replaced to save time."""
    texts = fake_files(noise=1.0)
    series = {k: fd.parse(texts[s], c) for k, (_, s, c) in fd.SOURCES.items()}
    panel = fr.build_panel(series["sp500"], series["vix"]["close"])
    forecasts, _ = fr.walk_forward(panel, "2020-01-01", garch=False)
    forecasts.insert(3, "GARCH", forecasts["HAR"] * 1.5)
    real = fr.walk_forward

    def fake(p, first, garch=True):
        return (forecasts, 7) if garch else real(p, first, garch)

    monkeypatch.setattr(fr, "walk_forward", fake)
    text = fr.run(series, {}, first="2020-01-01")
    cells = [[c.strip() for c in line.strip("|").split("|")] for line in text.splitlines() if line.startswith("|")]
    header, row = cells[0], cells[2]
    whole = fr.compare_periods(forecasts, panel.rows.index)[0]
    assert row[0] == "whole period" and row[1] == str(whole.n)
    assert {m: row[header.index(m)] for m in fr.MODELS} == {m: f"{whole.loss[m]:.4f}" for m in fr.MODELS}
    assert len(set(row[2:7])) == 5
    assert f"({whole.test.gain / whole.loss['adjusted VIX']:.2%} of its loss), t = {whole.test.t:.2f}" in text
    table = fr.cndr_table(fr.gap_signal(forecasts), series["cndr"]["cndr"], series["tbill"]["close"], panel.rows.index)
    error = -fr.cndr_out_of_sample(table, panel.rows.index)
    assert abs(error) > 1e-4 and f"changes the squared error by {error:+.2%} against" in text
    assert "GARCH fits that did not converge: 7" in text
    assert "the pre-test of 2026-12-24 had tried 5 forecasts" in text


def test_command_line(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("QUANTDESK_DATA_DIR", raising=False)
    with pytest.raises(SystemExit):
        cli.main(["forecast-test"])
    (tmp_path / "repo" / ".git").mkdir(parents=True)
    with pytest.raises(SystemExit):
        cli.main(["forecast-test", "--data", str(tmp_path / "repo" / "x")])
    seen = {}

    def load(root, refresh):
        seen.update(root=root, refresh=refresh)
        return {}, {}

    monkeypatch.setattr(fd, "load", load)
    monkeypatch.setattr(fr, "run", lambda series, notes: "# report\n")
    out = tmp_path / "result" / "r.md"
    assert cli.main(["forecast-test", "--data", str(tmp_path / "d"), "--refresh", "--out", str(out)]) == 0
    assert out.read_text() == "# report\n" and seen == {"root": (tmp_path / "d").resolve(), "refresh": True}

    def broken(root, refresh):
        raise ValueError("VIX_History.csv: blocked")

    monkeypatch.setattr(fd, "load", broken)
    capsys.readouterr()
    assert cli.main(["forecast-test", "--data", str(tmp_path / "d")]) == 1
    assert "ERROR VIX_History.csv: blocked" in capsys.readouterr().err
