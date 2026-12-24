"""Theme rotation: hold the strongest themes, step aside when they are falling.

Once a month every theme is ranked by its average return over several lookback windows. The top
``top_n`` are held in equal weight. A slot stays in cash when its theme trades below its own moving
average. Signals use the close of day t and earn returns from day t + 2 (traded at the close of
t + 1), so no future prices are used.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

LOOKBACKS = (63, 126, 252)


def momentum_scores(prices: pd.DataFrame, lookbacks: tuple[int, ...] = LOOKBACKS) -> pd.DataFrame:
    """Average trailing return over the lookback windows (NaN until the longest one is available)."""
    return sum(prices / prices.shift(n) - 1 for n in lookbacks) / len(lookbacks)


def rebalance_dates(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last trading day of every completed month."""
    days = pd.Series(index, index=index)
    last = days.groupby([index.year, index.month]).last()
    return pd.DatetimeIndex(last.iloc[:-1])


def target_weights(scores: pd.DataFrame, trend_ok: pd.DataFrame, dates: pd.DatetimeIndex, top_n: int) -> pd.DataFrame:
    """Equal weights for the top themes on each date; a slot whose trend is down stays in cash."""
    out = pd.DataFrame(0.0, index=dates, columns=scores.columns)
    for day in dates:
        for name in scores.loc[day].nlargest(top_n).index:
            if trend_ok.loc[day, name]:
                out.loc[day, name] = 1 / top_n
    return out


def strategy_returns(
    prices: pd.DataFrame, targets: pd.DataFrame, cost_bps: float = 15.0
) -> tuple[pd.Series, pd.Series]:
    """Daily net returns and turnover. Weights are held constant between rebalances."""
    rets = prices.pct_change(fill_method=None).fillna(0.0)
    weights = targets.reindex(prices.index).ffill().shift(2).fillna(0.0)
    turnover = weights.diff().abs().sum(axis=1).fillna(0.0)
    net = (weights * rets).sum(axis=1) - turnover * cost_bps / 1e4
    return net, turnover


def metrics(returns: pd.Series) -> dict[str, float]:
    equity = (1 + returns).cumprod()
    years = len(returns) / 252
    vol = returns.std() * np.sqrt(252)
    drawdown = equity / equity.cummax().clip(lower=1.0) - 1
    return {
        "cagr": equity.iloc[-1] ** (1 / years) - 1,
        "vol": vol,
        "sharpe": returns.mean() * 252 / vol if vol > 0 else np.nan,
        "max_drawdown": drawdown.min(),
    }


@dataclass
class RotationResult:
    returns: pd.Series
    turnover: pd.Series
    targets: pd.DataFrame
    scores: pd.DataFrame
    trend_ok: pd.DataFrame

    @property
    def metrics(self) -> dict[str, float]:
        return metrics(self.returns)

    def current(self) -> pd.DataFrame:
        """Ranking on the latest day, strongest first."""
        table = pd.DataFrame({"score": self.scores.iloc[-1], "above_trend": self.trend_ok.iloc[-1]})
        return table.sort_values("score", ascending=False)


def backtest(
    prices: pd.DataFrame,
    top_n: int = 2,
    lookbacks: tuple[int, ...] = LOOKBACKS,
    trend_window: int = 200,
    cost_bps: float = 15.0,
) -> RotationResult:
    if not 1 <= top_n <= prices.shape[1]:
        raise ValueError("top_n must be between 1 and the number of themes")
    if not (prices.index.is_monotonic_increasing and prices.index.is_unique):
        raise ValueError("prices must be sorted from oldest to newest, with one row per date")
    if prices.isna().any().any():
        raise ValueError("prices contain missing values; align the series first")
    scores = momentum_scores(prices, lookbacks)
    trend_ok = prices > prices.rolling(trend_window).mean()
    dates = rebalance_dates(prices.index)
    dates = dates[dates >= prices.index[max(*lookbacks, trend_window)]]
    if len(dates) == 0:
        raise ValueError("not enough history for the chosen lookbacks")
    targets = target_weights(scores, trend_ok, dates, top_n)
    net, turnover = strategy_returns(prices, targets, cost_bps)
    start = prices.index.get_loc(dates[0]) + 2
    return RotationResult(net.iloc[start:], turnover.iloc[start:], targets, scores, trend_ok)


def random_pick_sharpes(
    prices: pd.DataFrame,
    result: RotationResult,
    top_n: int = 2,
    cost_bps: float = 15.0,
    n: int = 500,
    seed: int = 0,
) -> np.ndarray:
    """Sharpe ratios when themes are picked at random but the same trend filter and costs apply.

    If the real strategy does not beat most of these, the ranking itself has added nothing.
    """
    rng = np.random.default_rng(seed)
    dates = result.targets.index
    out = np.empty(n)
    for i in range(n):
        noise = pd.DataFrame(rng.random((len(dates), prices.shape[1])), index=dates, columns=prices.columns)
        targets = target_weights(noise, result.trend_ok, dates, top_n)
        net, _ = strategy_returns(prices, targets, cost_bps)
        out[i] = metrics(net.loc[result.returns.index])["sharpe"]
    return out


def to_markdown(
    prices: pd.DataFrame, benchmark: pd.Series, top_n: int = 2, cost_bps: float = 15.0, n: int = 300
) -> str:
    """Ranking, model weights and the comparison that decides whether the rule is worth anything."""
    res = backtest(prices, top_n=top_n, cost_bps=cost_bps)
    span = res.returns.index
    themes = prices.pct_change(fill_method=None).loc[span]
    rows = {
        f"Rotation (top {top_n})": res.metrics,
        "All themes, equal weight": metrics(themes.mean(axis=1)),
        f"Benchmark ({benchmark.name})": metrics(benchmark.pct_change(fill_method=None).loc[span]),
    }
    table = pd.DataFrame(rows).T
    beaten = float((random_pick_sharpes(prices, res, top_n, cost_bps, n) < res.metrics["sharpe"]).mean())
    held = res.targets.iloc[-1]
    held = ", ".join(f"{k} {v:.0%}" for k, v in held[held > 0].items()) or "none"
    cash = 1 - res.targets.iloc[-1].sum()
    return "\n".join([
        f"# Theme rotation ({span[-1]:%Y-%m-%d})",
        "",
        "Model output for research and education, not investment advice.",
        "",
        "## Ranking today",
        "",
        res.current().to_markdown(floatfmt="+.3f"),
        "",
        f"Weights set on {res.targets.index[-1]:%Y-%m-%d}: {held}; cash {cash:.0%}.",
        "",
        f"## Backtest {span[0]:%Y-%m-%d} to {span[-1]:%Y-%m-%d}, after {cost_bps:g} bps per trade",
        "",
        table.to_markdown(floatfmt=".2f"),
        "",
        f"The ranking beat {beaten:.0%} of random theme picks on Sharpe ratio. Below 95% it may be luck.",
        "",
    ])
