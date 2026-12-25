"""The test of ``docs/PRICE_ACTION_TEST.md``: run it once on the data and write down whatever comes out."""

from __future__ import annotations

import math

import pandas as pd

from . import price_action as pa
from .forecast_report import _p, _table, code_version
from .price_action_data import Panel, broken_weeks, build

# found with a probability of 80% in price_action_sim: before costs, after costs
DETECTABLE = {pa.RULES[0]: (0.0021, 0.0015), pa.RULES[1]: (0.0081, 0.0061), pa.RULES[2]: (0.0069, 0.0049)}
OTHER_COSTS = (0.001, 0.004)
SEEN_FROM = "2021-01-01"  # the pre-test covered this time
UNIT = {pa.RULES[0]: "week held", pa.RULES[1]: "trade", pa.RULES[2]: "trade"}


def _percent(value: float, digits: int = 3) -> str:
    return "" if math.isnan(value) else f"{value:+.{digits}%}"


def _interval(middle: float, half: float, digits: int = 3) -> str:
    if not math.isfinite(half):
        return f"{_percent(middle, digits)} (too few shifts)"
    low, high = _percent(middle - half, digits), _percent(middle + half, digits)
    return f"{_percent(middle, digits)} ({low} to {high})"


def _name(period: pa.Period) -> str:
    return f"{period[0][:4]}-{period[1][:4]}"


def _some(cases: list[str], most: int = 10) -> str:
    more = f" and {len(cases) - most} more" if len(cases) > most else ""
    return f"{len(cases)}" + (f" ({', '.join(cases[:most])}{more})" if cases else "")


def answer_line(name: str, e: pa.Estimate, v: pa.Verdict) -> str:
    """One sentence for each rule."""
    if v.answer == "yes":
        return f"- **{name}: yes** by the rule fixed in advance: {_percent(e.net)} per {UNIT[name]} after costs."
    if v.answer == "negative":
        return f"- **{name}: significantly worse than ordinary days**, also before costs ({_percent(e.gross)})."
    least, year = DETECTABLE[name][1], "per fund and year"
    below = e.net + e.half_width <= 0
    return (
        f"- **{name}: no evidence** of an advantage after costs. After costs {_interval(e.net, e.half_width)} "
        f"per {UNIT[name]}, or {_interval(e.net * e.per_year, e.half_width * e.per_year, 1)} {year}. "
        f"Smallest advantage after costs that the test finds with 80% probability: {least:.2%} per {UNIT[name]}, "
        f"or {least * e.per_year:.1%} {year}. "
        + ("The whole interval lies below zero." if below else "This does not prove that there is no advantage.")
    )


def period_rows(samples: dict[str, pa.Sample], periods: dict[str, pa.Period]) -> list[list[str]]:
    rows = []
    for name, sample in samples.items():
        for label, period in periods.items():
            e = pa.estimate(sample, period)
            if e is None:
                rows.append([name, label, "0", "", ""])
            else:
                rows.append(
                    [name, label, str(e.n), _interval(e.gross, e.half_width), _interval(e.net, e.half_width)]
                )
    return rows


def group_rows(samples: dict[str, pa.Sample]) -> list[list[str]]:
    """Each group of funds in the decision period, without a test."""
    rows = []
    for name, sample in samples.items():
        for group, funds in pa.GROUPS.items():
            own = [f for f in funds if f in sample.entries]
            part = pa.Sample(sample.entries[own], sample.returns[own], sample.ends, sample.lags, sample.joined)
            gross = pa.net_excess(part, [pa.DECISION], cost=0.0)
            rows.append([name, group, _percent(gross), _percent(pa.net_excess(part, [pa.DECISION]))])
    return rows


def unmeasured(sample: pa.Sample) -> int:
    """Trades of the decision period left out because their return cannot be measured."""
    entries, excess = pa.excess_returns(sample, [pa.DECISION])
    return int((entries & ~pd.notna(excess)).sum())


def run(series: dict[str, pd.DataFrame], notes: dict[str, str]) -> str:
    """The whole test as a Markdown report."""
    panel: Panel = build(series)
    samples = pa.samples(panel.adjusted)
    main = {name: pa.estimate(sample, pa.DECISION) for name, sample in samples.items()}
    if empty := [name for name, e in main.items() if e is None]:
        raise ValueError(f"no trade between {pa.DECISION[0]} and {pa.DECISION[1]}: {', '.join(empty)}")
    verdicts = pa.decide(samples, main)
    last = str(panel.adjusted.close.index[-1].date())
    periods = {
        **{_name(p): p for p in pa.SUBPERIODS},
        "from 2021 on (seen before)": (SEEN_FROM, last),
        "before 2022": (pa.DECISION[0], "2021-12-31"),
        "whole period": (pa.DECISION[0], last),
    }
    sides = {
        "signals from chart prices, without dividends": pa.samples(panel.adjusted, seen=panel.chart),
        "in at the close instead of the open": pa.samples(panel.adjusted, at_close=True),
    }
    k1 = main[pa.RULES[0]]
    lost = broken_weeks(panel)
    out = [
        "# Price action test: three rules on 25 funds",
        "",
        *(answer_line(name, main[name], verdicts[name]) for name in pa.RULES),
        "",
        "In brackets: 95% interval. Per fund and year: the result per trade times the trades of one fund in a year.",
        "",
        "This is a side question. A yes passes none of the three gates of the roadmap.",
        "",
        f"## Decision period, {_name(pa.DECISION)}",
        "",
        "Mean return per trade (K1: per week held) above that of ordinary days (K1: weeks) of the same fund, with 95%",
        "intervals.",
        "",
        *_table(
            ["Rule", "Trades or weeks", "Positions", "Before costs", "After costs", "Nothing is left at a cost of"],
            [
                [name, str(e.n), str(e.positions), _interval(e.gross, e.half_width), _interval(e.net, e.half_width),
                 f"{e.break_even:.2%}" if e.gross > 0 else "no gain before costs"]
                for name, e in main.items()
            ],
        ),  # fmt: skip
        f"A yes needs a gain after costs, p below {pa.LEVEL:g} after Holm, and a gain without any one subperiod.",
        "",
        *_table(
            ["Rule", "p after costs", "after Holm", *(f"After costs without {_name(p)}" for p in pa.SUBPERIODS),
             "p before costs", "after Holm"],
            [
                [name, _p(e.p_yes), _p(verdicts[name].p_yes), *(_percent(w) for w in verdicts[name].without),
                 _p(e.p_gross), _p(verdicts[name].p_gross)]
                for name, e in main.items()
            ],
        ),  # fmt: skip
        "A rule without a gain after costs has p = 1 there. The two last columns ask another question: does the rule",
        "differ from ordinary days before costs? Only they can make a rule significantly worse.",
        "",
        f"K1, weeks with a signal less weeks without, before costs: {_percent(k1.against_rest)}.",
        "",
        "In simulations these advantages are found with 80% probability (before costs, after costs); a smaller one may",
        "be missed: " + "; ".join(f"{name} {a:.2%}, {b:.2%}" for name, (a, b) in DETECTABLE.items()) + ".",
        "",
        "## Other periods (they do not change the answer)",
        "",
        *_table(["Rule", "Period", "Trades or weeks", "Before costs", "After costs"], period_rows(samples, periods)),
        "The pre-test of 2026-12-24 had looked at 2021 to 2026, so rows that contain these years are no new evidence.",
        "",
        "## Side checks, decision period (they do not change the answer)",
        "",
        *_table(
            ["Rule", "Check", "Trades or weeks", "Before costs", "After costs"],
            [
                [name, label, str(e.n), _interval(e.gross, e.half_width), _interval(e.net, e.half_width)]
                for label, other in sides.items()
                for name, e in ((n, pa.estimate(s, pa.DECISION)) for n, s in other.items())
                if e is not None
            ],
        ),
        *_table(
            ["Rule", *(f"After costs of {c:.2%}" for c in OTHER_COSTS)],
            [[name, *(_percent(e.gross - e.cost * c / pa.COST) for c in OTHER_COSTS)] for name, e in main.items()],
        ),
        *_table(["Rule", "Group", "Before costs", "After costs"], group_rows(samples)),
        "## Data",
        "",
        *(f"- {note}" for note in notes.values()),
        *(f"- {rule}: {_some(cases)}" for rule, cases in panel.issues.items()),
        "- trades or weeks left out because a price is missing or the period ends first: "
        + ", ".join(f"{name} {unmeasured(s)}" for name, s in samples.items()),
        "",
        f"### Weeks that K1 loses to bad prices, {_name(pa.DECISION)}: {len(lost)}",
        "",
        "Left out: the return of the week cannot be measured, because the open of its first day or of the first day of",
        "the next week is not valid. No signal: a price that the signal needs is not valid. A large move alone never",
        "makes a price invalid.",
        "",
        *(_table(["Fund", "Week from", "Effect", "Bad day and reason"], [list(row) for row in lost]) if lost else []),
        "Days that break a rule are not used and never corrected. Prices are adjusted for splits and dividends.",
        "",
        "## How many things were tried",
        "",
        f"3 main tests with one setting each, {len(sides)} side checks, {len(OTHER_COSTS)} other costs, {len(periods)} "
        f"other periods and {len(pa.GROUPS)} groups. All were fixed in advance.",
        "Before that, the pre-test of 2026-12-24 had tried six rules on 9 stocks and funds with data from 2021 to 2026",
        "and returns over 21 days; none was significant. The share of weeks with a K1 signal had been counted on",
        "closes of the S&P 500 from 2000 to 2020 (about 59%), without looking at returns.",
        "",
        "## What this cannot show",
        "",
        "The result is about broad funds, not single stocks, and only about the rules as written, not about somebody",
        "who reads a chart. The cost is an assumption: real spreads of the early years are unknown. All funds in the",
        "list still exist today. Old opening prices may be unreliable; the side check with the close shows that.",
        "",
        f"Code: {code_version()}",
    ]
    return "\n".join(out) + "\n"
