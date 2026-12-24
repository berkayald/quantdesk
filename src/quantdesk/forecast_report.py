"""The forecast test of ``docs/FORECAST_TEST.md``: run it once on the data and write down whatever comes out."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluation import Comparison, diebold_mariano, holm, qlike
from .forecast import HORIZON, MODELS, Panel, build_panel, walk_forward
from .forecast_sim import LAGS

BENCHMARK, CHALLENGER = "adjusted VIX", "HAR+VIX"
CRITICAL_T = 1.9603  # from forecast_sim, fixed before the first run on real data
DETECTABLE = "about 7% of the adjusted VIX loss"  # from forecast_sim
PRETEST = (pd.Timestamp("2023-12-21"), pd.Timestamp("2026-11-23"))
CNDR_LAUNCH = pd.Timestamp("2015-08-03")
CRISES = (2008, 2020)
CNDR_START = 1260  # days of signals before the first out-of-sample CNDR forecast
RATE_CARRY = 5  # days an interest rate may be old


@dataclass(frozen=True)
class Period:
    name: str
    n: int
    loss: dict[str, float]
    test: Comparison | None  # None where the period is too short for a test


@dataclass(frozen=True)
class Slope:
    """Regression of the CNDR excess return on the signal."""

    name: str
    n: int
    slope: float
    t: float
    p: float | None  # None where the period is too short for a test


def _mask_periods(index: pd.DatetimeIndex, ends: pd.Series) -> dict[str, tuple[np.ndarray, bool]]:
    """Name -> (days, whether to test). ``ends`` is the last day of the outcome of each forecast."""
    year = index.year
    pretest = (index >= PRETEST[0]) & (index <= PRETEST[1])
    return {
        "whole period": (np.ones(len(index), dtype=bool), True),
        "before the pre-test (outcome over by 2023-12-20)": ((ends < PRETEST[0]).to_numpy(), True),
        "pre-test period, 2023-12-21 to 2026-11-23": (pretest, True),
        "2008": (year == 2008, False),
        "2020": (year == 2020, False),
        "without 2008 and 2020": (~np.isin(year, CRISES), False),
    }


def _outcome_end(index: pd.DatetimeIndex, calendar: pd.DatetimeIndex, days: int) -> pd.Series:
    position = calendar.get_indexer(index) + days
    ends = np.where(position < len(calendar), position, -1)
    return pd.Series(calendar[ends], index=index).where(ends >= 0)


def compare_periods(forecasts: pd.DataFrame, calendar: pd.DatetimeIndex) -> list[Period]:
    """Mean QLIKE of every model, and the main comparison, in each period."""
    scored = forecasts.dropna()
    losses = pd.DataFrame({m: qlike(scored["outcome"], scored[m]) for m in MODELS}, index=scored.index)
    out = []
    for name, (mask, tested) in _mask_periods(losses.index, _outcome_end(losses.index, calendar, HORIZON)).items():
        part = losses[mask]
        test = None
        if tested and len(part) > 10 * HORIZON:
            test = diebold_mariano(part[BENCHMARK], part[CHALLENGER], HORIZON, LAGS)
        out.append(Period(name, len(part), part.mean().to_dict(), test))
    return out


def verdict(periods: list[Period], critical: float = CRITICAL_T) -> str:
    """The rule fixed in advance: yes, fragile yes or no."""
    by_name = {p.name: p for p in periods}
    main = by_name["whole period"].test
    if main is None:
        raise ValueError("too few forecasts for the main comparison")
    if not (main.gain > 0 and main.p < 0.05 and main.t > critical):
        return "no"
    calm = by_name["without 2008 and 2020"].loss
    return "yes" if calm[CHALLENGER] < calm[BENCHMARK] else "fragile yes"


def side_comparisons(forecasts: pd.DataFrame) -> dict[str, tuple[Comparison, float]]:
    """HAR and GARCH against the adjusted VIX, with Holm-corrected p-values."""
    scored = forecasts.dropna()
    base = qlike(scored["outcome"], scored[BENCHMARK])
    tests = {m: diebold_mariano(base, qlike(scored["outcome"], scored[m]), HORIZON, LAGS) for m in ("HAR", "GARCH")}
    corrected = holm({m: c.p for m, c in tests.items()})
    return {m: (c, corrected[m]) for m, c in tests.items()}


def separate_series(forecasts: pd.DataFrame) -> tuple[int, int]:
    """Of the 21 series without overlap: in how many HAR+VIX is better, and in how many with p < 0.05."""
    better = significant = 0
    for k in range(HORIZON):
        part = forecasts.iloc[k::HORIZON].dropna()
        c = diebold_mariano(
            qlike(part["outcome"], part[BENCHMARK]), qlike(part["outcome"], part[CHALLENGER]), horizon=1, lags=0
        )
        better += c.gain > 0
        significant += c.gain > 0 and c.p < 0.05
    return better, significant


def lagged_vix(prices: pd.DataFrame, vix: pd.Series, first: str) -> Comparison:
    """The main comparison again, with the VIX close of the day before in both models."""
    lagged, _ = walk_forward(build_panel(prices, vix, vix_lag=1), first, garch=False)
    lagged = lagged.dropna()
    base, new = (qlike(lagged["outcome"], lagged[m]) for m in (BENCHMARK, CHALLENGER))
    return diebold_mariano(base, new, HORIZON, LAGS)


def third_fridays(calendar: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The third Friday of each month, or the trading day before it when the exchange is closed."""
    first = calendar[0].to_period("M")
    days = pd.period_range(first, calendar[-1].to_period("M"), freq="M").to_timestamp()
    fridays = [d + pd.Timedelta(days=(4 - d.weekday()) % 7 + 14) for d in days]
    inside = [d for d in fridays if calendar[0] <= d <= calendar[-1]]
    return calendar[calendar.searchsorted(inside, side="right") - 1]


def gap_signal(forecasts: pd.DataFrame) -> pd.Series:
    """How dear options are: ln(VIX^2) less the log of our forecast, above zero when the VIX is higher."""
    return np.log(forecasts["raw VIX"] / forecasts[CHALLENGER])


def cndr_table(signal: pd.Series, cndr: pd.Series, tbill: pd.Series, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """For each signal day t: the signal and the CNDR return from the close of t+1 to t+22, less interest.

    Only days with both values of the index and an interest rate at most five trading days old are kept.
    """
    level = cndr.where(cndr > 0).reindex(calendar)
    rate = tbill.reindex(calendar).ffill(limit=RATE_CARRY)
    days = pd.Series(calendar, index=calendar)
    nights = (days.shift(-HORIZON - 1) - days.shift(-1)).dt.days
    interest = rate.shift(-1) / 100 * nights / 360
    excess = level.shift(-HORIZON - 1) / level.shift(-1) - 1 - interest
    return pd.DataFrame({"signal": signal, "excess": excess.reindex(signal.index)}).dropna()


def _slope(name: str, table: pd.DataFrame, lags: int, tested: bool = True) -> Slope:
    import statsmodels.api as sm

    fit = sm.OLS(table["excess"].to_numpy(), sm.add_constant(table["signal"].to_numpy())).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": True}, use_t=True
    )
    p = float(fit.pvalues[1]) if tested else None
    return Slope(name, len(table), float(fit.params[1]), float(fit.tvalues[1]), p)


def cndr_slopes(table: pd.DataFrame, calendar: pd.DatetimeIndex) -> list[Slope]:
    """The regression in each period, before and after the index was published, and from roll to roll."""
    ends = _outcome_end(table.index, calendar, HORIZON + 1)
    masks = _mask_periods(table.index, ends)
    masks["before the launch of CNDR (outcome over by 2015-08-02)"] = ((ends < CNDR_LAUNCH).to_numpy(), True)
    masks["from the launch of CNDR on"] = (table.index >= CNDR_LAUNCH, True)
    return [
        _slope(name, table[mask], LAGS, tested)
        for name, (mask, tested) in masks.items()
        if mask.sum() > (10 * HORIZON if tested else HORIZON)
    ]


def predicts(whole: Slope) -> bool:
    """The rule for the second question: sellers of dear options earn more, with p < 0.05."""
    return whole.slope > 0 and whole.p is not None and whole.p < 0.05


def roll_to_roll(signal: pd.Series, cndr: pd.Series, tbill: pd.Series, calendar: pd.DatetimeIndex) -> Slope:
    """The same question on the index's own months: signal the day before a roll, return until the next roll."""
    rolls = third_fridays(calendar)
    level = cndr.where(cndr > 0).reindex(rolls)
    rate = tbill.reindex(calendar).ffill(limit=RATE_CARRY).reindex(rolls)
    days = pd.Series(rolls, index=rolls)
    excess = level.shift(-1) / level - 1 - rate / 100 * (days.shift(-1) - days).dt.days / 360
    before = calendar[np.maximum(calendar.get_indexer(rolls) - 1, 0)]
    table = pd.DataFrame({"signal": signal.reindex(before).to_numpy(), "excess": excess.to_numpy()}).dropna()
    return _slope("from roll to roll, once a month", table, lags=1)


def cndr_out_of_sample(table: pd.DataFrame, calendar: pd.DatetimeIndex) -> float:
    """1 - squared error with the signal / squared error with the past mean; above zero means it helped.

    A forecast on day t uses only returns that ended by t.
    """
    x, y = table["signal"].to_numpy(), table["excess"].to_numpy()
    position = calendar.get_indexer(table.index)
    with_signal = with_mean = 0.0
    for i in range(CNDR_START, len(table)):
        n = int(np.searchsorted(position, position[i] - HORIZON - 1, side="right"))
        mean_x, mean_y = x[:n].mean(), y[:n].mean()
        slope = ((x[:n] - mean_x) @ (y[:n] - mean_y)) / ((x[:n] - mean_x) @ (x[:n] - mean_x))
        with_signal += (y[i] - mean_y - slope * (x[i] - mean_x)) ** 2
        with_mean += (y[i] - mean_y) ** 2
    return float(1 - with_signal / with_mean) if with_mean else float("nan")


def second_source(prices: pd.DataFrame, other: pd.Series | None, limit: float = 0.001) -> list[pd.Timestamp] | None:
    """Days on which the daily return differs by more than ``limit`` between the sources; None without one."""
    if other is None:
        return None
    both = pd.DataFrame({"a": prices["close"], "b": other})
    both = np.log(both.where(both > 0).dropna()).diff().dropna()
    return list(both.index[(both["a"] - both["b"]).abs() > limit]) if len(both) else None


def code_version() -> str:
    """The commit of the running code, and whether files were changed after it."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(Path(__file__).parent), *args], capture_output=True, text=True, check=True, timeout=30
        ).stdout.strip()

    try:
        return git("rev-parse", "HEAD") + (" with local changes" if git("status", "--porcelain") else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown (not a git checkout)"


def _p(value: float | None) -> str:
    return "" if value is None else ("<0.001" if value < 0.001 else f"{value:.3f}")


def _count(days: list[pd.Timestamp], most: int = 10) -> str:
    if not days:
        return "0 days"
    more = f" and {len(days) - most} more" if len(days) > most else ""
    return f"{len(days)} days ({', '.join(str(d.date()) for d in days[:most])}{more})"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(r) + " |" for r in (header, ["---"] * len(header), *rows)] + [""]


ANSWERS = {
    "yes": "**Yes.** HAR+VIX forecast better than the adjusted VIX by the rule fixed in advance.",
    "fragile yes": "**Fragile yes.** HAR+VIX was better over the whole period, but not without 2008 and 2020.",
    "no": "**No.** There is no evidence that we forecast the volatility of the S&P 500 better than the VIX.",
}


def run(series: dict[str, pd.DataFrame], notes: dict[str, str], first: str = "2000-01-01") -> str:
    """The whole test as a Markdown report."""
    prices, vix = series["sp500"], series["vix"]["close"]
    panel: Panel = build_panel(prices, vix)
    calendar = panel.rows.index
    forecasts, failed = walk_forward(panel, first)
    periods = compare_periods(forecasts, calendar)
    answer = verdict(periods)
    side = side_comparisons(forecasts)
    better, significant = separate_series(forecasts)
    lagged = lagged_vix(prices, vix, first)
    signal = gap_signal(forecasts)
    cndr, tbill = series["cndr"]["cndr"], series["tbill"]["close"]
    table = cndr_table(signal, cndr, tbill, calendar)
    slopes = [*cndr_slopes(table, calendar), roll_to_roll(signal, cndr, tbill, calendar)]
    r2 = cndr_out_of_sample(table, calendar)
    differing = second_source(prices, series["check"]["close"] if "check" in series else None)

    main = periods[0].test
    scored = forecasts.dropna()
    mse = {m: float(((scored[m] - scored["outcome"]) ** 2).mean()) for m in MODELS}
    out = [
        "# Forecast test: 21-day volatility of the S&P 500 against the VIX",
        "",
        ANSWERS[answer],
        "",
        f"Mean QLIKE gain of HAR+VIX over the adjusted VIX: {main.gain:.5f} "
        f"({main.gain / periods[0].loss[BENCHMARK]:.2%} of its loss), t = {main.t:.2f}, p = {_p(main.p)}. "
        f"A yes needs a positive gain, p < 0.05 and t above {CRITICAL_T:.4f}.",
        f"In simulations a gain of {DETECTABLE} is found with 80% probability; a smaller one may be missed.",
        "",
        "## Mean QLIKE by period (lower is better)",
        "",
        *_table(
            ["Period", "Days", *MODELS, "Gain of HAR+VIX over adjusted VIX", "t", "p"],
            [
                [p.name, str(p.n), *(f"{p.loss[m]:.4f}" for m in MODELS),
                 f"{p.loss[BENCHMARK] - p.loss[CHALLENGER]:+.5f}",
                 f"{p.test.t:.2f}" if p.test else "", _p(p.test.p if p.test else None)]
                for p in periods
            ],
        ),  # fmt: skip
        "The pre-test of 2026-12-24 had already shown the result for its period, so only the row before it is new",
        "evidence. The decision uses the whole period, as fixed in advance. No p-value is given for single years: a",
        "year has only 12 periods without overlap.",
        "",
        "## Side results (they do not change the answer)",
        "",
        *_table(
            ["Against the adjusted VIX", "Gain", "t", "p", "p after Holm"],
            [[m, f"{c.gain:+.5f}", f"{c.t:.2f}", _p(c.p), _p(h)] for m, (c, h) in side.items()],
        ),
        f"- VIX of the day before in both models (the VIX closes at 16:15, the S&P 500 at 16:00 New York time): "
        f"gain {lagged.gain:+.5f}, t = {lagged.t:.2f}, p = {_p(lagged.p)}, {lagged.n} days.",
        f"- 21 series without overlap: HAR+VIX is better in {better}, with p < 0.05 in {significant}.",
        "- Mean squared error of the variance: " + ", ".join(f"{m} {v:.6f}" for m, v in mse.items()) + ".",
        "",
        "## Does the gap between the VIX and the forecast predict CNDR?",
        "",
        (
            "**Yes:** the CNDR excess return of the next 21 days was higher when the VIX was high against the forecast."
            if predicts(slopes[0])
            else "**No evidence** that the gap predicts the CNDR excess return of the next 21 days."
        ),
        "",
        *_table(
            ["Period", "Observations", "Slope", "t", "p"],
            [[s.name, str(s.n), f"{s.slope:+.4f}", "" if s.p is None else f"{s.t:.2f}", _p(s.p)] for s in slopes],
        ),
        f"Out of sample the signal changes the squared error by {-r2:+.2%} against the past mean "
        "(negative means better)." if np.isfinite(r2) else "Too few days for an out-of-sample check.",
        "",
        "CNDR trades at the middle of bid and ask without commissions, and its history before 2015-08-03 was",
        "calculated afterwards. A link here is not a profit after costs.",
        "",
        "## Data",
        "",
        *(f"- {note}" for note in notes.values()),
        *(f"- {rule}: {_count(days)}" for rule, days in panel.issues.items()),
        f"- forecast days without an outcome, or left out by these rules: "
        f"{int((calendar >= pd.Timestamp(first)).sum()) - len(scored)}, among them the last {HORIZON}",
        f"- signal days without a CNDR value or interest rate, or whose return is not over: {len(signal) - len(table)}",
        f"- GARCH fits that did not converge: {failed}",
        "- could not be checked with a second source"
        if differing is None
        else f"- return differs by more than 0.1 points from the second source: {_count(differing)}",
        "",
        "## How many things were tried",
        "",
        f"{len(MODELS)} models, 1 main comparison, 2 side comparisons, 1 check with yesterday's VIX and "
        f"{len(slopes)} regressions on CNDR. All were fixed in advance.",
        "Before that, the pre-test of 2026-12-24 had tried 5 forecasts, 1 comparison of HAR+VIX with the adjusted VIX",
        "and 1 regression on CNDR, on data that the period since 2023-12-21 covers again.",
        "",
        f"Code: {code_version()}",
    ]
    return "\n".join(out) + "\n"
