"""Daily series: downloaded once into the data folder, then always read from there."""

from __future__ import annotations

import hashlib
import urllib.request
from datetime import date, datetime, timezone
from io import StringIO
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

CBOE = "https://cdn-api.cboe.com/api/global/us_indices/daily_prices/"
START = "1990-01-01"
# name -> (file, source, columns that must be there)
SOURCES = {
    "sp500": ("GSPC.csv", "yahoo:^GSPC", ("high", "low", "close")),
    "vix": ("VIX_History.csv", CBOE + "VIX_History.csv", ("close",)),
    "cndr": ("CNDR_History.csv", CBOE + "CNDR_History.csv", ("cndr",)),
    "tbill": ("IRX.csv", "yahoo:^IRX", ("close",)),
    "check": ("SPX_stooq.csv", "https://stooq.com/q/d/l/?s=^spx&i=d", ("close",)),
}
OPTIONAL = ("check",)
Sources = dict[str, tuple[str, str, tuple[str, ...]]]


def parse(text: str, columns: tuple[str, ...], today: date | None = None) -> pd.DataFrame:
    """Read a CSV of daily values with a date column; US dates (12/24/2026) or ISO dates.

    A date that appears twice is used once if the values agree and is an error if they do not. Values of
    ``today`` or later are dropped, because the day may not be over. Missing values stay missing.
    """
    raw = pd.read_csv(StringIO(text))
    raw.columns = [str(c).strip().lower() for c in raw.columns]
    if missing := [c for c in ("date", *columns) if c not in raw.columns]:
        raise ValueError(f"no column {', '.join(missing)}")
    dates = raw["date"].astype(str).str.strip()
    us = dates.str.fullmatch(r"\d{1,2}/\d{1,2}/\d{4}").all()
    index = pd.to_datetime(dates, format="%m/%d/%Y") if us else pd.to_datetime(dates.str[:10], format="%Y-%m-%d")
    df = raw[list(columns)].apply(pd.to_numeric, errors="coerce").set_axis(pd.DatetimeIndex(index, name="date"))
    df = df.reset_index().drop_duplicates().set_index("date").sort_index()
    if df.index.has_duplicates:
        day = df.index[df.index.duplicated()][0]
        raise ValueError(f"two different values for {day.date()}")
    if today is not None:
        df = df[df.index < pd.Timestamp(today)]
    if df.empty:
        raise ValueError("no rows")
    return df


def _download(source: str) -> str:
    if source.startswith("yahoo:"):
        import yfinance as yf

        raw = yf.download(
            source.removeprefix("yahoo:"), start=START, interval="1d", auto_adjust=False, progress=False
        )
        if isinstance(raw.columns, pd.MultiIndex):  # yfinance >= 0.2.40 returns (field, ticker)
            raw.columns = raw.columns.get_level_values(0)
        return raw.rename_axis("Date").to_csv()
    request = urllib.request.Request(source, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=60) as answer:
        return answer.read().decode("utf-8-sig")


def load(
    root: Path, refresh: bool = False, download=_download, now: datetime | None = None
) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    """The series of the forecast test, and one line about each file. See ``load_series``."""
    return load_series(root / "forecast", SOURCES, OPTIONAL, refresh, download, now)


def load_series(
    folder: Path, sources: Sources, optional: tuple[str, ...] = (), refresh: bool = False, download=_download,
    now: datetime | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    """The series, and one line about each file. A series that is optional and unavailable is left out.

    Files that exist are used as they are, so a second run gives the same result; ``refresh`` replaces them.
    A download is checked before it is saved, so a bad answer never overwrites a good file. Only days that
    were over at the time of the download are saved: a half-finished day in the file would look complete to
    every later run.
    """
    today = (now or datetime.now(timezone.utc)).astimezone(ZoneInfo("America/New_York")).date()
    series, notes = {}, {}
    for name, (file, source, columns) in sources.items():
        path = folder / file
        try:
            if refresh or not path.exists():
                finished = parse(download(source), columns, today)
                folder.mkdir(parents=True, exist_ok=True)
                path.write_text(finished.to_csv(lineterminator="\n"), encoding="utf-8", newline="\n")
            df = parse(path.read_text(encoding="utf-8-sig"), columns, today)
        except Exception as exc:  # any library or network error
            if name in optional:
                notes[name] = f"{file}: not available"
                continue
            raise ValueError(f"{file} ({source}): {exc or type(exc).__name__}") from exc
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
        series[name] = df
        notes[name] = f"{file}: {len(df)} days, {df.index[0].date()} to {df.index[-1].date()}, sha256 {digest}"
    return series, notes
