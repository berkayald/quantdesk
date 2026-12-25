"""How often do the price rules look useful when they are not, and what advantage can the test find?

Invented funds follow a common market and moves of their own. The volatility is persistent and rises after losses,
but nobody can forecast a return. Open, high and low come from steps within the day. The rules and the decision run
on these prices exactly as on real ones. Run ``python -m quantdesk.price_action_sim`` to reproduce the numbers in
``docs/PRICE_ACTION_TEST.md``. No market data is used.
"""

from __future__ import annotations

import argparse
import math
import os
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial

import numpy as np
import pandas as pd

from . import price_action as pa
from .evaluation import holm

FIRST, LAST = "1999-10-01", "2020-12-31"  # the decision period and the days its first signals look back on
STEPS = 13  # half hours of a trading day
NIGHT = 0.25  # share of the daily variance that comes before the open
DRIFT = 0.07 / 252  # expected daily return of every fund, always the same
LOG_VARIANCE_SD = 0.9
LEVERAGE = 0.6  # correlation between a loss today and a rise of the log variance
MARKET = 0.16 / math.sqrt(252)
CHECK_SEED = 1_000_000  # first seed of the histories that check the level; those that set it start at 0
BORDER_SEED = 2_000_000  # first seed of the histories in which the advantage only pays the costs
SHIFTS = 999  # shifts drawn per history; the real test uses all


@dataclass(frozen=True)
class World:
    persistence: float  # of the daily log variance
    own: float  # factor on the part of the volatility that a fund does not share with the market


WORLDS = {
    "normal": World(0.98, 1.0),
    "more persistent volatility": World(0.995, 1.0),
    "funds move more together": World(0.98, 0.4),
}
# group -> exposure to the market and yearly volatility of its own
KINDS = {"US sectors": (1.0, 0.12), "countries": (1.1, 0.15), "bonds": (-0.15, 0.08), "gold": (0.1, 0.16)}
# total advantage of a trade (K1: of a week) in the power runs
ADVANTAGES = {
    pa.RULES[0]: (0.002, 0.003, 0.004, 0.005, 0.0065, 0.008),
    pa.RULES[1]: (0.004, 0.006, 0.008, 0.010, 0.0125, 0.015),
    pa.RULES[2]: (0.004, 0.006, 0.008, 0.010, 0.0125, 0.015),
}


def _variance(shocks: np.ndarray, phi: float) -> np.ndarray:
    """Factor with mean one on the daily variance: an AR(1) in logs, driven by the shocks of the days before."""
    from scipy.signal import lfilter

    steps = shocks * LOG_VARIANCE_SD * math.sqrt(1 - phi**2)
    steps[0] = shocks[0] * LOG_VARIANCE_SD
    return np.exp(lfilter([1.0], [1.0, -phi], steps, axis=0) - LOG_VARIANCE_SD**2 / 2)


def _moves(rng: np.random.Generator, days: int, funds: int, phi: float) -> tuple[np.ndarray, np.ndarray]:
    """Moves of every step (the night first) in units of a normal day, and the variance factor of each day."""
    share = np.sqrt(np.r_[NIGHT, np.full(STEPS, (1 - NIGHT) / STEPS)]).astype(np.float32)
    moves = rng.standard_normal((days, STEPS + 1, funds), dtype=np.float32) * share[None, :, None]
    total = moves.sum(axis=1).astype(float)
    news = rng.standard_normal((days, funds))
    shocks = np.vstack([rng.standard_normal((1, funds)), (-LEVERAGE * total + math.sqrt(1 - LEVERAGE**2) * news)[:-1]])
    return moves, _variance(shocks, phi)


def invent(rng: np.random.Generator, world: World, calendar: pd.DatetimeIndex) -> pa.Prices:
    """One history of all funds. The expected return of the next days never depends on the past."""
    days, names = len(calendar), list(pa.FUNDS)
    kind = [KINDS[next(g for g, members in pa.GROUPS.items() if f in members)] for f in names]
    beta = np.array([k[0] for k in kind])
    own = np.array([k[1] for k in kind]) * world.own / math.sqrt(252)
    market, market_factor = _moves(rng, days, 1, world.persistence)
    single, single_factor = _moves(rng, days, len(names), world.persistence)
    market_sd = MARKET * np.sqrt(market_factor)
    single_sd = own * np.sqrt(single_factor)
    path = market * (market_sd * beta)[:, None, :] + single * single_sd[:, None, :]
    # with half the variance taken off each step, the expected simple return is the same whatever the volatility
    share = np.r_[NIGHT, np.full(STEPS, (1 - NIGHT) / STEPS)][None, :, None]
    path += share * (DRIFT - ((market_sd * beta) ** 2 + single_sd**2) / 2)[:, None, :]
    path = np.cumsum(path, axis=1)
    before = np.vstack([np.zeros((1, len(names))), np.cumsum(path[:-1, -1], axis=0)])

    def frame(values: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(100 * np.exp(before + values), index=calendar, columns=names)

    opened, closed = frame(path[:, 0]), frame(path[:, -1])
    return pa.Prices(opened, frame(path.max(axis=1)), frame(path.min(axis=1)), closed, closed.notna())


def with_advantage(p: pa.Prices, held: np.ndarray, daily: float) -> pa.Prices:
    """The same prices, but each fund earns ``daily`` more between open and close on the days it is held."""
    gain = np.cumsum(held * daily, axis=0)
    before = np.vstack([np.zeros((1, held.shape[1])), gain[:-1]])
    return pa.Prices(p.open * np.exp(before), p.high, p.low, p.close * np.exp(gain), p.valid)


def held_days(sample: pa.Sample, calendar: pd.DatetimeIndex) -> np.ndarray:
    """The days on which each fund is held, on the daily calendar."""
    entries = sample.entries.to_numpy()
    if sample.joined:
        first, last = pa.weeks(calendar)
        return np.repeat(entries, last - first + 1, axis=0)
    held = np.zeros_like(entries)
    for back in range(pa.HOLD):
        held[back:] |= entries[: len(entries) - back]
    return held


def _shifts(seed: int, rows: int) -> Sequence[int]:
    if rows - 1 <= SHIFTS:
        return range(1, rows)
    return 1 + np.random.default_rng([seed, rows]).choice(rows - 1, SHIFTS, replace=False)


def _calendar() -> pd.DatetimeIndex:
    return pd.bdate_range(FIRST, LAST)


def _estimates(samples: dict[str, pa.Sample], seed: int) -> dict[str, pa.Estimate]:
    return {name: pa.estimate(s, pa.DECISION, shifts=partial(_shifts, seed)) for name, s in samples.items()}


def null_run(seed: int, world: str) -> list[float]:
    """When no rule has an advantage: three p-values without costs, three for "yes", three results before costs."""
    rng = np.random.default_rng([seed, list(WORLDS).index(world)])
    found = _estimates(pa.samples(invent(rng, WORLDS[world], _calendar())), seed)
    return [f(e) for f in (lambda e: e.p_gross, lambda e: e.p_yes, lambda e: e.gross) for e in found.values()]


def improved(prices: pa.Prices, sample: pa.Sample, advantage: float) -> pa.Sample:
    """The same signals, but each trade (K1: each week held) earns ``advantage`` more."""
    calendar = prices.close.index
    better = with_advantage(prices, held_days(sample, calendar), advantage / (5 if sample.joined else pa.HOLD))
    make = pa.weekly_sample if sample.joined else pa.daily_sample
    # the signals stay those of the first world: only what follows them changes
    fresh = make(better, pd.DataFrame(False, sample.entries.index, prices.close.columns), pa.FUNDS)
    return pa.Sample(sample.entries, fresh.returns, fresh.ends, fresh.lags, fresh.joined)


def border_run(seed: int, world: str, level: float) -> list[float]:
    """When the advantage of each rule only pays its costs: three p-values for "yes", three answers, three results.

    Part of an advantage raises the mean of ordinary days, so the advantage put in is larger than the costs: it is the
    one that raises the result before costs by exactly the costs. Each rule gets it in its own copy of the history,
    because trades of two rules on the same days would earn both.
    """
    prices = invent(np.random.default_rng([seed, list(WORLDS).index(world)]), WORLDS[world], _calendar())
    changed = {}
    for name, sample in pa.samples(prices).items():
        before = pa.net_excess(sample, [pa.DECISION], 0.0)
        cost = before - pa.net_excess(sample, [pa.DECISION])
        gain = pa.net_excess(improved(prices, sample, cost), [pa.DECISION], 0.0) - before
        changed[name] = improved(prices, sample, cost * cost / gain)
    found = _estimates(changed, seed)
    answers = pa.decide(changed, found, level)
    return [
        *(e.p_yes for e in found.values()),
        *(float(v.answer == "yes") for v in answers.values()),
        *(e.net for e in found.values()),
    ]


def power_run(seed: int, level: float) -> list[tuple[float, ...]]:
    """For each rule and advantage: the answer yes (1 or 0), the results before and after costs, and in a year.

    Only one rule at a time has an advantage; the other two are tested with it, as Holm's correction needs.
    """
    prices = invent(np.random.default_rng([seed, 100]), WORLDS["normal"], _calendar())
    plain = pa.samples(prices)
    base = _estimates(plain, seed)
    out = []
    for name, advantages in ADVANTAGES.items():
        for advantage in advantages:
            changed = improved(prices, plain[name], advantage)
            e = pa.estimate(changed, pa.DECISION, shifts=partial(_shifts, seed))
            verdict = pa.decide({**plain, name: changed}, {**base, name: e}, level)[name]
            out.append((float(verdict.answer == "yes"), e.gross, e.net, e.net * e.per_year))
    return out


def smallest_p(p_values: np.ndarray) -> np.ndarray:
    """The smallest Holm-corrected p-value of each history: any alarm means that this one is below the level."""
    return np.array([min(holm(dict(enumerate(row))).values()) for row in p_values])


def strict_level(smallest: dict[str, np.ndarray], wanted: float = 0.05) -> float:
    """The rule fixed before the real data: 0.05, or lower until no world has more than 5% false alarms."""
    level = wanted
    for values in smallest.values():
        allowed = math.floor(wanted * len(values))
        limit = np.sort(values)[allowed]  # with "p < limit" at most ``allowed`` histories give an alarm
        level = min(level, float(limit))
    return math.floor(level * 1000 + 1e-9) / 1000


def detectable(power: Sequence[float], effect: Sequence[float], wanted: float = 0.8) -> float:
    """The smallest effect found with the wanted probability, by linear interpolation; missing if none is."""
    for i, share in enumerate(power):
        if share >= wanted:
            if i == 0:
                return float(effect[0])
            weight = (wanted - power[i - 1]) / (share - power[i - 1])
            return float(effect[i - 1] + weight * (effect[i] - effect[i - 1]))
    return float("nan")


def wilson(count: int, n: int) -> tuple[float, float]:
    """95% interval of a share (Wilson, 1927)."""
    z = 1.96
    middle, half = (count / n + z**2 / (2 * n)), z * math.sqrt(count / n * (1 - count / n) / n + z**2 / (4 * n**2))
    return max(0.0, (middle - half) / (1 + z**2 / n)), min(1.0, (middle + half) / (1 + z**2 / n))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m quantdesk.price_action_sim", description=__doc__.splitlines()[0])
    p.add_argument("--runs", type=int, default=2000, help="histories per world, twice: to set and to check the level")
    p.add_argument("--power-runs", type=int, default=500, help="histories for the power")
    p.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1), help="worker processes")
    p.add_argument("--part", choices=("alarms", "border", "power", "all"), default="all",
                   help="border and power alone use the fixed level")  # fmt: skip
    a = p.parse_args(argv)
    level = pa.LEVEL
    if a.part in ("alarms", "all"):
        first = _alarms(range(a.runs), a.jobs)
        _print_alarms("first histories", first, 0.05)
        level = strict_level({world: smallest_p(r[:, :3]) for world, r in first.items()})
        print(f"level: {level}", flush=True)
        _print_alarms("new histories", _alarms(range(CHECK_SEED, CHECK_SEED + a.runs), a.jobs), level)
    if a.part in ("border", "all"):
        _print_border(a.runs, a.jobs, level)
    if a.part in ("power", "all"):
        _print_power(a.power_runs, a.jobs, level)
    return 0


def _alarms(seeds: range, jobs: int, run: Callable[..., list[float]] = null_run) -> dict[str, np.ndarray]:
    with ProcessPoolExecutor(jobs) as workers:
        return {world: np.array(list(workers.map(partial(run, world=world), seeds, chunksize=5))) for world in WORLDS}


def _share(hits: np.ndarray) -> str:
    low, high = wilson(int(hits.sum()), len(hits))
    return f"{hits.mean():.2%} ({low:.2%} to {high:.2%})"


def _print_alarms(title: str, runs: dict[str, np.ndarray], level: float) -> None:
    print(f"No rule has an advantage, {title}: share of histories with p < {level:g}")
    print("world | histories | K1, K2, K3 alone (in brackets: with a loss) | any alarm without costs | any yes")
    for world, r in runs.items():
        alarm, loss = r[:, :3] < level, r[:, 6:] < 0
        cells = [", ".join(f"{a:.1%} ({b:.1%})" for a, b in zip(alarm.mean(0), (alarm & loss).mean(0), strict=True))]
        for part in (r[:, :3], r[:, 3:6]):
            cells.append(_share(smallest_p(part) < level))
        print(" | ".join([world, str(len(r)), *cells]), flush=True)


def _print_border(runs: int, jobs: int, level: float) -> None:
    found = _alarms(range(BORDER_SEED, BORDER_SEED + runs), jobs, partial(border_run, level=level))
    print(f"Every rule earns its costs and no more: share of histories with a false yes, level {level:g}")
    print("world | histories | K1, K2, K3 alone, p only | any after Holm, p only | any yes by the rule | mean result")
    for world, r in found.items():
        alone = ", ".join(f"{share:.1%}" for share in (r[:, :3] < level).mean(0))
        mean = ", ".join(f"{m:+.3%}" for m in r[:, 6:].mean(0))
        cells = [_share(smallest_p(r[:, :3]) < level), _share(r[:, 3:6].any(axis=1))]
        print(" | ".join([world, str(len(r)), alone, *cells, mean]), flush=True)


def _print_power(runs: int, jobs: int, level: float) -> None:
    with ProcessPoolExecutor(jobs) as workers:
        r = np.array(list(workers.map(partial(power_run, level=level), range(runs), chunksize=2)))
        print("rule | advantage put in | yes | mean before costs | mean after costs | after costs per fund and year")
        row = 0
        for name, advantages in ADVANTAGES.items():
            part = r[:, row : row + len(advantages)].mean(axis=0)
            row += len(advantages)
            for advantage, (yes, gross, net, year) in zip(advantages, part, strict=True):
                print(f"{name} | {advantage:.2%} | {yes:.1%} | {gross:.2%} | {net:.2%} | {year:.1%}")
            found = [detectable(part[:, 0], part[:, column]) for column in (1, 2, 3)]
            print(f"{name}: found with 80% probability: {found[0]:.2%} before costs, {found[1]:.2%} after costs, "
                  f"{found[2]:.1%} per fund and year", flush=True)  # fmt: skip


if __name__ == "__main__":
    raise SystemExit(main())
