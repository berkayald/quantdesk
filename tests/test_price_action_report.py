"""Prices of the funds: rules for bad days and dividends. The report and the command."""

import re
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from quantdesk import cli, storage
from quantdesk import price_action as pa
from quantdesk import price_action_data as pd_
from quantdesk import price_action_report as pr
from quantdesk import price_action_sim as sim

DAYS = pd.bdate_range("2000-01-03", periods=120)
STARTS = dict.fromkeys(("AAA", "BBB", "CCC"), "2000-01-01")


def fund(index=DAYS, level=100.0):
    return pd.DataFrame(
        {"open": level, "high": level * 1.01, "low": level * 0.99, "close": level * 1.005,
         "adj close": level * 1.005, "volume": 1000.0}, index=index, dtype=float,
    )  # fmt: skip


@pytest.fixture
def series():
    return {name: fund() for name in STARTS}


def issue(panel, start):
    return next(cases for rule, cases in panel.issues.items() if rule.startswith(start))


# --- rules for the data


@pytest.mark.parametrize(
    "change, rule",
    [
        ({"open": np.nan}, "price missing"),
        ({"close": 0.0}, "price missing"),
        ({"adj close": np.nan}, "price missing"),
        ({"adj close": -1.0}, "price missing"),
        ({"high": np.inf}, "price missing"),
        ({"open": 101.5}, "price missing"),  # above the high
        ({"open": 98.5}, "price missing"),  # below the low
        ({"close": 101.5}, "price missing"),
        ({"close": 98.5}, "price missing"),
        ({"high": 98.0}, "price missing"),
        ({"volume": 0.0}, "no volume"),
        ({"volume": np.nan}, "no volume"),
    ],
)
def test_a_bad_day_is_counted_and_not_used(series, change, rule):
    for column, value in change.items():
        series["BBB"].loc[DAYS[50], column] = value
    panel = pd_.build(series, STARTS)
    assert issue(panel, rule) == [f"BBB {DAYS[50].date()}"]
    assert not panel.adjusted.valid.loc[DAYS[50], "BBB"] and (~panel.adjusted.valid).sum().sum() == 1
    assert not panel.chart.valid.loc[DAYS[50], "BBB"]
    assert sum(len(cases) for cases in panel.issues.values()) == 1


def test_rounding_is_no_contradiction(series):
    series["AAA"].loc[DAYS[5], "open"] = 101.0 * (1 + 0.9e-4)
    series["AAA"].loc[DAYS[6], "close"] = 99.0 * (1 - 0.9e-4)
    assert pd_.build(series, STARTS).adjusted.valid.all(axis=None)


def test_a_missing_row_and_a_day_of_one_fund_only(series):
    series["AAA"] = series["AAA"].drop(DAYS[10])
    extra = pd.Timestamp("2000-01-08")  # a Saturday
    series["CCC"] = pd.concat([series["CCC"], fund([extra])]).sort_index()
    panel = pd_.build(series, STARTS)
    assert issue(panel, "no row") == [f"AAA {DAYS[10].date()}"] and issue(panel, "day left out") == ["2000-01-08"]
    assert panel.adjusted.close.index.equals(DAYS) and not panel.adjusted.valid.loc[DAYS[10], "AAA"]


def test_the_calendar_asks_only_the_funds_that_exist():
    """Early days have one fund of three; later a day needs two."""
    series = {"AAA": fund(), "BBB": fund(DAYS[60:]), "CCC": fund(DAYS[60:].delete(5))}
    calendar, dropped = pd_.common_calendar(series)
    assert calendar.equals(DAYS) and not dropped
    series["BBB"] = fund(DAYS[60:].delete(5))
    calendar, dropped = pd_.common_calendar(series)
    assert dropped == [DAYS[65]] and len(calendar) == len(DAYS) - 1


def test_few_valid_days_and_jumps_are_listed(series):
    series["AAA"].loc[DAYS[30:33], "volume"] = 0
    series["BBB"].loc[DAYS[70] :, ["open", "high", "low", "close", "adj close"]] *= 1.3
    series["CCC"].loc[DAYS[70] :, ["open", "high", "low", "close"]] *= 1.3  # a split: the adjusted close does not move
    series["CCC"].loc[DAYS[90] :, ["open", "high", "low", "close", "adj close"]] *= 1.2
    series["AAA"].loc[DAYS[95] :, ["open", "high", "low", "close", "adj close"]] *= 0.7
    panel = pd_.build(series, STARTS)
    few = issue(panel, "fewer than 90% valid days in the 20")
    assert few == [f"AAA {d.date()}" for d in DAYS[33:51]]  # as long as all three are among the last 20
    assert not issue(panel, "fewer than 90% valid days in the 60")
    assert issue(panel, "moved more than 25%") == [f"BBB {DAYS[70].date()}", f"AAA {DAYS[95].date()}"]
    assert panel.adjusted.valid.loc[DAYS[70], "BBB"]


def test_only_days_in_the_test_are_counted_and_late_histories_are_named(series):
    series["AAA"].loc[DAYS[5], "volume"] = 0
    series["CCC"] = series["CCC"].iloc[20:]
    panel = pd_.build(series, {**STARTS, "AAA": str(DAYS[6].date())})
    assert not issue(panel, "no volume") and issue(panel, "history starts") == [f"CCC {DAYS[20].date()}"]


def test_weeks_that_k1_loses(series):
    """DAYS start on a Monday, so week j starts on day 5 j. The list must say what the trades really do."""
    series["AAA"].loc[DAYS[50], "volume"] = 0  # a first day: weeks 9 and 10 cannot be measured, week 12 has no signal
    series["AAA"].loc[DAYS[79], "close"] = 0.0  # a last day: week 16 has no signal
    series["BBB"] = series["BBB"].drop(DAYS[52])  # a Wednesday does not matter
    raw = ["open", "high", "low", "close", "adj close"]
    series["CCC"].loc[DAYS[60] :, raw] *= 2  # neither does a large move
    panel = pd_.build(series, STARTS)
    day = [str(d.date()) for d in DAYS]
    assert pd_.broken_weeks(panel, starts=STARTS) == [
        ("AAA", day[45], "left out", f"{day[50]} no volume"),
        ("AAA", day[50], "left out", f"{day[50]} no volume"),
        ("AAA", day[60], "no signal", f"{day[50]} no volume"),
        ("AAA", day[80], "no signal", f"{day[79]} {pd_.BAD_PRICE}"),
    ]
    sample = pa.weekly_sample(panel.adjusted, pa.weekly_signal(panel.adjusted), STARTS)
    assert list(sample.returns.index[:-1][sample.returns["AAA"].iloc[:-1].isna()]) == [DAYS[45], DAYS[50]]
    assert sample.returns[["BBB", "CCC"]].iloc[:-1].notna().all(axis=None)
    assert list(sample.entries.index[2:][~sample.entries["AAA"].iloc[2:]]) == [DAYS[60], DAYS[80]]
    # only weeks of the period and of the fund's own time
    period = (day[46], day[79])
    assert [row[1] for row in pd_.broken_weeks(panel, period, STARTS)] == [day[50], day[60]]
    assert not pd_.broken_weeks(panel, (day[40], day[49]), STARTS)  # the week from day 45 ends after the period
    assert not pd_.broken_weeks(panel, starts={**STARTS, "AAA": day[81]})


def test_dividends_adjust_all_four_prices(series):
    """2% are paid on day 60. The price falls by as much, the adjusted one does not."""
    raw = ["open", "high", "low", "close"]
    before = series["AAA"].index < DAYS[60]
    series["AAA"].loc[~before, [*raw, "adj close"]] *= 0.98
    series["AAA"].loc[before, "adj close"] *= 0.98
    panel = pd_.build(series, STARTS)
    for name, value in zip(raw, (100.0, 101.0, 99.0, 100.5), strict=True):
        np.testing.assert_allclose(getattr(panel.adjusted, name)["AAA"], value * 0.98)
        np.testing.assert_allclose(getattr(panel.chart, name)["AAA"], np.where(before, value, value * 0.98))
    # on the chart the dividend looks like a fall below the lows of the last 20 days
    assert panel.chart.low["AAA"].iloc[60] < panel.chart.low["AAA"].iloc[40:60].min()
    assert panel.adjusted.low["AAA"].iloc[60] == pytest.approx(panel.adjusted.low["AAA"].iloc[40:60].min())


def csv(frame):
    return frame.rename(columns=str.title).rename_axis("Date").to_csv()


def test_load_saves_finished_days_of_every_fund(tmp_path):
    asked = []

    def download(source):
        asked.append(source)
        return csv(fund(DAYS[:30]))

    now = datetime(2000, 2, 11, 20, 0, tzinfo=timezone.utc)  # the exchange is open on the last of the 30 days
    series, notes = pd_.load(tmp_path, download=download, now=now)
    assert asked == [f"yahoo:{f}" for f in pa.FUNDS] and list(series) == list(notes) == list(pa.FUNDS)
    assert all(df.index[-1] == DAYS[28] for df in series.values())
    assert DAYS[29].date().isoformat() not in (tmp_path / "price-action" / "GLD.csv").read_text()
    again, _ = pd_.load(tmp_path, download=None)
    assert again["XLB"].equals(series["XLB"]) and "sha256" in notes["XLB"]


def test_two_values_for_a_day_stop_the_program(tmp_path):
    twice = pd.concat([fund(DAYS[:5]), fund(DAYS[4:5], level=90.0)])
    with pytest.raises(ValueError, match="XLB.csv.*two different values"):
        pd_.load(tmp_path, download=lambda source: csv(twice))


# --- the report


@pytest.fixture(scope="module")
def invented():
    """Prices of all funds until 2022, without an advantage; dividends of 3% a year, two bad days."""
    p = sim.invent(np.random.default_rng(5), sim.WORLDS["normal"], pd.bdate_range("1999-10-01", "2022-06-30"))
    paid = np.exp(-0.03 / 252 * np.arange(len(p.close))[::-1])
    series = {}
    for name in pa.FUNDS:
        df = pd.DataFrame({f: getattr(p, f)[name] for f in pd_.FIELDS})
        series[name] = df.assign(**{"adj close": df["close"] * paid, "volume": 1000.0})
    series["XLK"].loc["2010-03-03", "volume"] = 0  # a Wednesday
    series["GLD"].loc["2012-06-04", "volume"] = 0  # a Monday
    return series


@pytest.fixture(scope="module")
def report(invented):
    return pr.run(invented, {"XLB": "XLB.csv: note"})


def test_report_without_an_advantage(invented, report):
    assert report.count("no evidence** of an advantage") == 3 and "This is a side question" in report
    panel = pd_.build(invented)
    e = pa.estimate(pa.samples(panel.adjusted)[pa.RULES[1]], pa.DECISION)
    row = next(line for line in report.splitlines() if line.startswith(f"| {pa.RULES[1]} | {e.n} "))
    assert f"| {e.gross:+.3%} ({e.gross - e.half_width:+.3%} to {e.gross + e.half_width:+.3%}) |" in row
    assert f"| {e.net:+.3%} ({e.net - e.half_width:+.3%} to {e.net + e.half_width:+.3%}) |" in row
    assert "- no volume: 2 (XLK 2010-03-03, GLD 2012-06-04)" in report and "- XLB.csv: note" in report
    assert "K1 loses to bad prices, 2000-2020: 3" in report
    assert "| GLD | 2012-05-28 | left out | 2012-06-04 no volume |" in report


def test_report_has_every_period_check_and_group(report):
    for name in pa.RULES:
        for label in ("2000-2006", "2007-2013", "2014-2020", "from 2021 on (seen before)", "before 2022",
                      "whole period", "signals from chart prices, without dividends",
                      "in at the close instead of the open", *pa.GROUPS):  # fmt: skip
            assert f"| {name} | {label} | " in report, (name, label)
    assert "six rules on 9 stocks" in report and "about 59%" in report and "cannot show" in report


def test_other_periods_and_side_checks_are_what_they_say(invented, report):
    panel = pd_.build(invented)
    plain = pa.samples(panel.adjusted)
    chart = pa.samples(panel.adjusted, seen=panel.chart)
    late = pa.samples(panel.adjusted, at_close=True)
    for name in pa.RULES:
        for label, s, period in (
            ("from 2021 on (seen before)", plain[name], ("2021-01-01", "2022-06-30")),
            ("before 2022", plain[name], ("2000-01-01", "2021-12-31")),
            ("signals from chart prices, without dividends", chart[name], pa.DECISION),
            ("in at the close instead of the open", late[name], pa.DECISION),
        ):
            held = pa.excess_returns(s, [period])
            n, gross = int((held[0] & np.isfinite(held[1])).sum()), pa.net_excess(s, [period], cost=0.0)
            assert f"| {name} | {label} | {n} | {gross:+.3%} (" in report


def test_report_columns(monkeypatch, invented):
    """Every number of the main tables stands under its own heading."""
    e = pa.Estimate(100, 40, 0.0123, 0.0011, 0.004, np.arange(1, 100) / 30, 0.0345)
    monkeypatch.setattr(pr.pa, "estimate", lambda *a, **k: e)
    verdict = pa.Verdict("yes", 0.0121, 0.0232, (0.0051, 0.0062, 0.0073))
    monkeypatch.setattr(pr.pa, "decide", lambda samples, main: dict.fromkeys(pa.RULES, verdict))
    text = pr.run(invented, {})
    lines = text.splitlines()

    def cells(heading):
        at = next(i for i, line in enumerate(lines) if line.startswith("| Rule |") and heading in line)
        names, values = ([c.strip() for c in lines[k].strip("|").split("|")] for k in (at, at + 2))
        return list(zip(names, values, strict=True))[1:]

    half = e.half_width
    assert cells("Nothing is left") == [
        ("Trades or weeks", "100"), ("Positions", "40"),
        ("Before costs", f"+1.230% ({0.0123 - half:+.3%} to {0.0123 + half:+.3%})"),
        ("After costs", f"+1.120% ({0.0112 - half:+.3%} to {0.0112 + half:+.3%})"),
        ("Nothing is left at a cost of", "3.08%"),
    ]  # fmt: skip
    assert cells("p after costs") == [
        ("p after costs", f"{e.p_yes:.3f}"), ("after Holm", "0.012"),
        ("After costs without 2000-2006", "+0.510%"), ("After costs without 2007-2013", "+0.620%"),
        ("After costs without 2014-2020", "+0.730%"), ("p before costs", f"{e.p_gross:.3f}"), ("after Holm", "0.023"),
    ]  # fmt: skip
    assert cells("After costs of") == [("After costs of 0.10%", "+1.175%"), ("After costs of 0.40%", "+1.010%")]
    assert "before costs: +3.450%" in text and text.count(": yes** by the rule") == 3


def test_answer_lines(monkeypatch):
    monkeypatch.setitem(pr.DETECTABLE, pa.RULES[2], (0.0091, 0.0071))

    def line(answer, gross):
        e = pa.Estimate(100, 100, gross, 0.002, 0.001, np.arange(1, 100) / 30, 0.0, 5.0)
        return pr.answer_line(pa.RULES[2], e, pa.Verdict(answer, 1, 1, ()))

    # the 95th of 99 shifts is 95 / 30 standard errors, and a fund has five trades in a year
    unsure = line("no evidence", 0.001)
    assert "After costs -0.100% (-0.417% to +0.217%) per trade, or -0.5% (-2.1% to +1.1%) per fund and year" in unsure
    assert "80% probability: 0.71% per trade, or 3.6% per fund and year. This does not prove" in unsure
    assert "whole interval lies below zero" in line("no evidence", -0.003)
    assert "interval" not in line("no evidence", 0.0) + unsure
    assert "significantly worse" in line("negative", -0.01) and "(-1.000%)" in line("negative", -0.01)
    assert "**K3 breakout: yes** " in line("yes", 0.01) and "+0.800% per trade after costs" in line("yes", 0.01)


def test_groups_and_unmeasured_trades(invented):
    samples = pa.samples(pd_.build(invented).adjusted)
    rows = {(r[0], r[1]): r[2:] for r in pr.group_rows(samples)}
    s = samples[pa.RULES[1]]
    gold = pa.Sample(s.entries[["GLD"]], s.returns[["GLD"]], s.ends, s.lags, s.joined)
    e = pa.estimate(gold, pa.DECISION)
    assert rows[(pa.RULES[1], "gold")] == [f"{e.gross:+.3%}", f"{e.net:+.3%}"] and len(rows) == 12
    entries = s.entries["2000":"2020"].to_numpy()
    kept = pa.estimate(s, pa.DECISION).n
    assert pr.unmeasured(s) == entries.sum() - kept > 0


def test_without_trades_the_test_stops(invented):
    still = {f: fund(pd.bdate_range("1999-10-01", "2021-03-31")) for f in pa.FUNDS}
    with pytest.raises(ValueError, match="no trade between"):
        pr.run(still, {})


def test_command_line(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv(storage.ENV_VAR, raising=False)
    seen = {}

    def load(root, refresh):
        seen.update(root=root, refresh=refresh)
        return {"x": 1}, {"x": "note"}

    monkeypatch.setattr(pd_, "load", load)
    monkeypatch.setattr(pr, "run", lambda series, notes: f"# report {series} {notes}\n")
    out = tmp_path / "new" / "report.md"
    assert cli.main(["price-action-test", "--data", str(tmp_path), "--refresh", "--out", str(out)]) == 0
    assert seen == {"root": tmp_path.resolve(), "refresh": True} and out.read_text().startswith("# report {'x': 1}")
    cli.main(["price-action-test", "--data", str(tmp_path)])
    assert seen["refresh"] is False and "# report" in capsys.readouterr().out

    def broken(root, refresh):
        raise ValueError("XLB.csv: no rows")

    monkeypatch.setattr(pd_, "load", broken)
    assert cli.main(["price-action-test", "--data", str(tmp_path)]) == 1
    assert re.search("ERROR XLB.csv: no rows", capsys.readouterr().err)
    with pytest.raises(SystemExit):
        cli.main(["price-action-test"])  # no data folder
