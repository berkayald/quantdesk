"""Assemble all analyses into one Markdown report."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from . import indicators, montecarlo, options, stats, volatility


@dataclass
class OptionsConfig:
    """Inputs for the option section: the expiry and the at-the-money implied volatility."""

    expiry: date
    iv: float
    rate: float = 0.0375
    half_spread: float = 0.05
    commission: float = 0.65  # dollars per contract, each way
    strikes: list[float] = field(default_factory=list)


def strike_grid(s0: float) -> list[float]:
    """Strikes from 90% to 120% of the price, on whole dollars or a finer step for cheap stocks.

    The step is at most 5% of the price, so the strikes stay apart. Listed strikes may differ.
    """
    step = next((x for x in (1.0, 0.5, 0.1, 0.05) if x <= 0.05 * s0), 0.01)
    grid = {round(round(s0 * k / step) * step, 2) for k in (0.9, 0.95, 1.0, 1.05, 1.1, 1.2)}
    return sorted(k for k in grid if k > 0)


@dataclass
class Report:
    ticker: str
    as_of: str
    indicators: dict
    volatility: dict
    garch: volatility.GarchFit
    tests: dict
    monte_carlo: pd.DataFrame
    options: pd.DataFrame | None = None

    def to_markdown(self) -> str:
        i, v, g, t = self.indicators, self.volatility, self.garch, self.tests
        lines = [
            f"# {self.ticker} quant report ({self.as_of})",
            "",
            "Model output for research and education, not investment advice.",
            "",
            "## Snapshot",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Close | {i['close']:.2f} |",
            f"| RSI(14) / percentile in sample | {i['rsi14']:.1f} / {i['rsi_percentile']:.0%} |",
            f"| 20-day z-score / %B | {i['zscore20']:+.2f} / {i['pctb20']:.2f} |",
            f"| SMA 20 / 50 / 200 | {i['sma20']:.2f} / {i['sma50']:.2f} / {i['sma200']:.2f} |",
            f"| ATR(14) | {i['atr14']:.2f} ({i['atr14'] / i['close']:.1%} of price) |",
            "",
            "## Buyers vs sellers",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Chaikin money flow (20d) | {i['cmf20']:+.3f} |",
            f"| Money flow index (14d) | {i['mfi14']:.1f} |",
            f"| Up/down volume ratio (20d) | {i['updown_vol20']:.2f} |",
            f"| OBV change (20d) | {i['obv_change20']:,.0f} |",
            f"| VWAP over sample | {i['vwap_all']:.2f} |",
            f"| Share of sample volume traded above today's price | {i['volume_share_above_price']:.0%} |",
            "",
            "## Volatility (annualized)",
            "",
            "| Estimator | Value |",
            "|---|---|",
            f"| Close-to-close 20d / 60d / sample | {v['vol_cc20']:.0%} / {v['vol_cc60']:.0%} / {v['vol_all']:.0%} |",
            f"| Parkinson 20d / Garman-Klass 20d | {v['vol_parkinson20']:.0%} / {v['vol_gk20']:.0%} |",
            f"| GARCH(1,1)-t alpha / beta / persistence | {g.alpha:.3f} / {g.beta:.3f} / {g.persistence:.3f} |",
            f"| GARCH forecast next day / next 21d | {g.forecast_vol(1):.0%} / {g.forecast_vol(21):.0%} |",
            f"| Skew / excess kurtosis | {v['skew']:.2f} / {v['excess_kurtosis']:.2f} |",
            "",
            "## Is anything predictable?",
            "",
            "| Test | Result |",
            "|---|---|",
            f"| Ljung-Box (10 lags) p-value | {t['ljung_box_p']:.3f} |",
            f"| Variance ratio q=5 (VR, p) | {t['vr5'][0]:.2f}, {t['vr5'][1]:.3f} |",
            f"| Variance ratio q=10 (VR, p) | {t['vr10'][0]:.2f}, {t['vr10'][1]:.3f} |",
            "",
            "## Monte Carlo (zero drift)",
            "",
            self.monte_carlo.to_markdown(floatfmt=".2f"),
            "",
            "`touch_X` is the share of paths with at least one daily close at or beyond X. Moves within the day",
            "are not simulated, so the chance of trading at X at some moment is higher.",
        ]
        if self.options is not None and not self.options.empty:
            table = self.options.to_markdown(floatfmt=".2f")
            lines += ["", "## Option candidates (model prices, hold then sell)", "", table]
        return "\n".join(lines) + "\n"


def build_report(
    df: pd.DataFrame,
    ticker: str,
    sims: int = 20000,
    horizons: tuple[int, ...] = (5, 21, 63),
    opt: OptionsConfig | None = None,
    hold_trading_days: int = 8,
    seed: int = 0,
) -> Report:
    as_of = df.index[-1].date()
    hold_calendar_days = options.calendar_days(hold_trading_days)
    if opt is not None:
        dte = (opt.expiry - as_of).days  # counted from the data, not from the day the report is run
        if dte < hold_calendar_days:
            raise ValueError(
                f"expiry {opt.expiry} is {dte} days after the last price ({as_of}); "
                f"the holding period needs {hold_calendar_days}"
            )
    close = df["close"]
    r = volatility.log_returns(close)
    s0 = float(close.iloc[-1])
    ind = indicators.snapshot(df)
    vol = volatility.summary(df)
    fit = volatility.fit_garch(r)
    tests = {
        "ljung_box_p": stats.ljung_box_p(r),
        "vr5": stats.variance_ratio(r, 5),
        "vr10": stats.variance_ratio(r, 10),
    }
    hmax = max(max(horizons), hold_trading_days)
    paths = {
        "Bootstrap": montecarlo.block_bootstrap(r, s0, hmax, n=sims, seed=seed),
        "GARCH-t": montecarlo.garch_t(fit, s0, hmax, n=sims, seed=seed + 1),
    }
    step = ind["atr14"] * 3
    levels = [round(s0 + step, 2), round(s0 - step, 2)]
    rows = []
    for name, p in paths.items():
        for h in horizons:
            row = {"model": name, "days": h, **montecarlo.summarize(p, s0, h, levels)}
            rows.append(row)
    mc = pd.DataFrame(rows).set_index(["model", "days"])

    opt_df = None
    if opt is not None:
        strikes = opt.strikes or strike_grid(s0)
        cands = [options.long_call(k) for k in strikes]
        cands += [options.bull_call_spread(a, b) for a in strikes for b in strikes if b > a]
        out = []
        for strat in cands:
            res = [
                options.evaluate(strat, s0, p, dte, opt.iv, opt.rate, hold_trading_days,
                                 hold_calendar_days, opt.half_spread, commission=opt.commission)
                for p in paths.values()
            ]
            avg = {k: float(np.mean([x[k] for x in res])) for k in res[0]}
            out.append({"strategy": strat.name, **avg})
        opt_df = pd.DataFrame(out).set_index("strategy").sort_values("expected_return", ascending=False)

    return Report(ticker, str(as_of), ind, vol, fit, tests, mc, opt_df)
