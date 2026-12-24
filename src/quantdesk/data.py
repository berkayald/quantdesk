"""Loading daily OHLCV price data.

Every module in quantdesk works on one shape of data: a DataFrame indexed by
date with the columns ``open, high, low, close, volume``. This module is the
only place that knows where the data comes from.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

COLUMNS = ["open", "high", "low", "close", "volume"]


def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower().replace("adj close", "adj_close") for c in df.columns]
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"price data is missing columns: {missing}")
    df.index = pd.to_datetime(df.index)
    df.index.name = "date"
    df = df[COLUMNS].astype(float).sort_index()
    df = df[~df.index.duplicated(keep="last")].dropna(subset=["close"])
    return df


def load_csv(path: str | Path) -> pd.DataFrame:
    """Read a CSV with a date column and open/high/low/close/volume columns."""
    raw = pd.read_csv(path)
    date_col = next((c for c in raw.columns if c.strip().lower() in ("date", "datetime", "time")), None)
    if date_col is None:
        raise ValueError("CSV needs a 'date' column")
    return _normalise(raw.set_index(date_col))


def load_yahoo(ticker: str, period: str = "2y") -> pd.DataFrame:
    """Download daily bars from Yahoo Finance (needs the optional ``yfinance`` package)."""
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("Install the data extra: pip install 'quantdesk[data]'") from exc
    raw = yf.download(ticker, period=period, interval="1d", auto_adjust=False, progress=False)
    if raw.empty:
        raise ValueError(f"no data returned for {ticker!r}")
    if isinstance(raw.columns, pd.MultiIndex):  # yfinance >= 0.2.40 returns (field, ticker)
        raw.columns = raw.columns.get_level_values(0)
    return _normalise(raw)


def load_prices(ticker: str | None = None, csv: str | Path | None = None, period: str = "2y") -> pd.DataFrame:
    """Load prices from a CSV file if given, otherwise from Yahoo Finance."""
    if csv is not None:
        return load_csv(csv)
    if ticker is None:
        raise ValueError("give a ticker or a csv path")
    return load_yahoo(ticker, period)
