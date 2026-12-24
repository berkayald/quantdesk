"""Technical and order-flow indicators.

All functions take a price DataFrame (see ``quantdesk.data``) or a Series and
return a Series aligned to the input index, so they can be plotted or combined.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    """Wilder's Relative Strength Index (0-100)."""
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    down = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / down)


def zscore(close: pd.Series, n: int = 20) -> pd.Series:
    """Distance from the n-day mean in n-day standard deviations."""
    return (close - close.rolling(n).mean()) / close.rolling(n).std()


def bollinger_pctb(close: pd.Series, n: int = 20, k: float = 2.0) -> pd.Series:
    """%B: 0 at the lower band, 1 at the upper band."""
    m, s = close.rolling(n).mean(), close.rolling(n).std()
    return (close - (m - k * s)) / (2 * k * s)


def stochastic_k(df: pd.DataFrame, n: int = 14) -> pd.Series:
    lo, hi = df["low"].rolling(n).min(), df["high"].rolling(n).max()
    return 100 * (df["close"] - lo) / (hi - lo)


def typical_price(df: pd.DataFrame) -> pd.Series:
    return (df["high"] + df["low"] + df["close"]) / 3


def mfi(df: pd.DataFrame, n: int = 14) -> pd.Series:
    """Money Flow Index: a volume-weighted RSI."""
    tp = typical_price(df)
    flow = tp * df["volume"]
    pos = flow.where(tp > tp.shift(), 0.0).rolling(n).sum()
    neg = flow.where(tp < tp.shift(), 0.0).rolling(n).sum()
    return 100 - 100 / (1 + pos / neg)


def cmf(df: pd.DataFrame, n: int = 20) -> pd.Series:
    """Chaikin Money Flow: > 0 means closes near the highs on heavy volume (buying pressure)."""
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    clv = ((df["close"] - df["low"]) - (df["high"] - df["close"])) / rng
    return (clv * df["volume"]).rolling(n).sum() / df["volume"].rolling(n).sum()


def obv(df: pd.DataFrame) -> pd.Series:
    """On-balance volume."""
    return (np.sign(df["close"].diff()).fillna(0) * df["volume"]).cumsum()


def up_down_volume_ratio(df: pd.DataFrame, n: int = 20) -> pd.Series:
    """Volume on up days divided by volume on down days over n days."""
    c, v = df["close"], df["volume"]
    up = v.where(c > c.shift(), 0.0).rolling(n).sum()
    down = v.where(c < c.shift(), 0.0).rolling(n).sum()
    return up / down


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    """Average True Range (simple moving average of the true range)."""
    prev = df["close"].shift()
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev).abs(), (df["low"] - prev).abs()], axis=1
    ).max(axis=1)
    return tr.rolling(n).mean()


def vwap(df: pd.DataFrame, start=None) -> float:
    """Volume-weighted average typical price from ``start`` (a date) to the end."""
    d = df.loc[start:] if start is not None else df
    tp = typical_price(d)
    return float((tp * d["volume"]).sum() / d["volume"].sum())


def volume_profile(df: pd.DataFrame, bin_width: float | None = None) -> pd.Series:
    """Share of traded volume per price bucket: a rough map of where holders' cost basis sits."""
    missing = df[["high", "low", "close", "volume"]].isna().any(axis=1)
    if missing.any():
        raise ValueError(f"price or volume missing on {missing.sum()} days, first on {df.index[missing][0]}")
    tp = typical_price(df)
    if bin_width is None:
        bin_width = float(np.round((tp.max() - tp.min()) / 25, 2)) or 0.01
    # a price on an edge opens its own bucket; the small term absorbs rounding such as 0.3 / 0.1 = 2.999...
    bucket = np.floor(tp / bin_width + 1e-9).astype(int).to_numpy()
    first = bucket.min()
    w = np.bincount(bucket - first, weights=df["volume"])
    return pd.Series(w / w.sum(), index=np.round((first + np.arange(len(w))) * bin_width, 4), name="volume_share")


def snapshot(df: pd.DataFrame) -> dict[str, float]:
    """The latest value of every indicator, as a flat dict for reports."""
    c = df["close"]
    last = float(c.iloc[-1])
    tp = typical_price(df)
    out = {
        "close": last,
        "rsi14": float(rsi(c).iloc[-1]),
        "zscore20": float(zscore(c).iloc[-1]),
        "pctb20": float(bollinger_pctb(c).iloc[-1]),
        "stoch14": float(stochastic_k(df).iloc[-1]),
        "mfi14": float(mfi(df).iloc[-1]),
        "cmf20": float(cmf(df).iloc[-1]),
        "updown_vol20": float(up_down_volume_ratio(df).iloc[-1]),
        "obv_change20": float(obv(df).iloc[-1] - obv(df).iloc[-21]) if len(df) > 21 else np.nan,
        "atr14": float(atr(df).iloc[-1]),
        "sma20": float(c.rolling(20).mean().iloc[-1]),
        "sma50": float(c.rolling(50).mean().iloc[-1]) if len(c) >= 50 else np.nan,
        "sma200": float(c.rolling(200).mean().iloc[-1]) if len(c) >= 200 else np.nan,
        "high": float(df["high"].max()),
        "low": float(df["low"].min()),
        "vwap_all": vwap(df),
        "volume_share_above_price": float(df["volume"][tp > last].sum() / df["volume"].sum()),
        "rsi_percentile": float((rsi(c).dropna() < rsi(c).iloc[-1]).mean()),
    }
    return out
