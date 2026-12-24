"""Daily storage of option chains: Parquet files on disk, read with DuckDB.

One call of ``write_chain`` stores one chain (all contracts of one underlying at one moment) as one
file that never changes afterwards::

    <data folder>/option_chains/v1/SPX/2026/20261224T204500Z_ibkr.parquet

What cannot be repaired later is refused: an unknown quote type, a time without a time zone, a
contract without an expiry. What is merely odd is kept: missing values stay missing, and bad quotes
are stored as they came and named in ``quote_issues``.
"""

from __future__ import annotations

import os
import re
import uuid
import warnings
from collections.abc import Iterable
from datetime import date, datetime, time, timezone
from pathlib import Path
from typing import NamedTuple
from zoneinfo import ZoneInfo

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ENV_VAR = "QUANTDESK_DATA_DIR"

_UTC, _TEXT, _DAY, _INT, _NUM = pa.timestamp("us", tz="UTC"), pa.string(), pa.date32(), pa.int64(), pa.float64()

# Fields may be added at the end; files written before that are read with the new field missing.
# Never rename a field or change its type: that needs a new version folder.
SCHEMA = pa.schema(
    [
        # the chain
        ("captured_at", _UTC),  # when the download of the chain started
        ("session_date", _DAY),  # date of captured_at at the exchange
        ("exchange_tz", _TEXT),
        ("source", _TEXT),
        ("contracts_requested", _INT),
        ("contracts_received", _INT),
        # the underlying; an index has a last price but no bid or ask
        ("underlying", _TEXT),
        ("underlying_bid", _NUM),
        ("underlying_ask", _NUM),
        ("underlying_last", _NUM),
        ("underlying_quote_type", _TEXT),
        ("underlying_quote_time", _UTC),
        # the contract
        ("expiry", _DAY),
        ("strike", _NUM),
        ("right", _TEXT),  # C or P
        ("multiplier", _INT),
        ("trading_class", _TEXT),  # tells SPX from SPXW
        ("currency", _TEXT),
        # the quote
        ("bid", _NUM),
        ("ask", _NUM),
        ("bid_size", _INT),
        ("ask_size", _INT),
        ("quote_type", _TEXT),
        ("quote_time", _UTC),
        ("quote_issues", _TEXT),  # empty if none, otherwise names joined by ";"
        # what the source computed
        ("iv", _NUM),  # a fraction: 0.51 means 51%
        ("delta", _NUM),
        ("gamma", _NUM),
        ("theta", _NUM),  # in currency per share and calendar day
        ("vega", _NUM),  # in currency per share and volatility point (0.01)
        ("iv_basis", _TEXT),  # the option price behind iv and the Greeks
        ("open_interest", _INT),
        # often unknown
        ("volume", _INT),
        ("contract_id", _INT),
        ("exercise_style", _TEXT),
        ("settlement", _TEXT),
        ("last_trade_date", _DAY),
        # what the times mean; see TIME_BASES and QUOTE_DELAYS
        ("quote_time_basis", _TEXT),
        ("underlying_quote_time_basis", _TEXT),
        ("quote_delay", _TEXT),
        ("underlying_quote_delay", _TEXT),
        ("greek_units", _TEXT),  # "unverified" as long as nobody has checked the units the source uses
        ("contracts_unlisted", _INT),  # requested, but the source says there is no such contract
        ("iv_underlying_price", _NUM),  # price of the underlying that the source used for iv and the Greeks
    ]
)

KEY = ["source", "captured_at", "underlying", "expiry", "strike", "right", "trading_class", "multiplier"]

# set by write_chain, not by the caller's table
_CHAIN_FIELDS = {
    "captured_at", "session_date", "exchange_tz", "source", "contracts_requested", "contracts_received",
    "contracts_unlisted", "underlying", "quote_issues", "quote_delay", "underlying_quote_delay", "greek_units",
}  # fmt: skip
_OPTIONAL = {
    "volume", "contract_id", "exercise_style", "settlement", "last_trade_date", "iv_underlying_price"
}  # fmt: skip
_NEVER_MISSING = ["expiry", "strike", "right", "multiplier", "trading_class", "currency", "quote_type"]
QUOTE_TYPES = ("live", "frozen", "delayed", "delayed_frozen")
# how far a price was behind the market when it arrived
QUOTE_DELAYS = {
    "live": "none",
    "frozen": "since the close",
    "delayed": "15-20 min",
    "delayed_frozen": "since the close",
}
TIME_BASES = ("exchange", "received")  # when the quote was made, or when it reached us
# factors from the source's units to the stored ones
THETA_UNITS = {"calendar_day": 1.0, "trading_day": 252 / 365, "year": 1 / 365}
VEGA_UNITS = {"point": 1.0, "unit": 1 / 100}
_ALLOWED = {
    "right": ("C", "P"),
    "quote_type": QUOTE_TYPES,
    "underlying_quote_type": QUOTE_TYPES,
    "iv_basis": ("bid", "ask", "last", "model"),
    "exercise_style": ("american", "european"),
    "settlement": ("AM", "PM"),
    "quote_time_basis": TIME_BASES,
    "underlying_quote_time_basis": TIME_BASES,
}
_WINDOWS_NAMES = {"CON", "PRN", "AUX", "NUL", *(f"{p}{i}" for p in ("COM", "LPT") for i in range(10))}


def data_dir(path: str | Path | None = None) -> Path:
    """The data folder: ``path`` or else the environment variable QUANTDESK_DATA_DIR.

    There is no default. A folder inside a git repository is refused, because market data must not
    end up in a public repository.
    """
    chosen = path if path is not None else os.environ.get(ENV_VAR)
    if chosen is None or not str(chosen).strip():
        raise ValueError(f"no data folder: pass one or set the environment variable {ENV_VAR}")
    root = Path(chosen).expanduser().resolve()
    for folder in (root, *root.parents):
        if (folder / ".git").exists():
            raise ValueError(f"the data folder {root} is inside the git repository {folder}; choose one outside")
    return root


def _safe_name(text: str) -> str:
    """A reversible file name for any symbol, also on Windows: ``BRK/B`` becomes ``BRK%2FB``.

    Lower-case letters are encoded too, because Windows does not tell ``a`` from ``A``.
    """
    keep = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
    name = "".join(c if c in keep else "".join(f"%{b:02X}" for b in c.encode()) for c in text)
    return f"%{ord(name[0]):02X}{name[1:]}" if name in _WINDOWS_NAMES else name


def _folder(root: Path, underlying: str) -> Path:
    return root / "option_chains" / "v1" / _safe_name(underlying)


def _chain_path(root: Path, underlying: str, captured_at: datetime, source: str) -> Path:
    stamp = f"{captured_at:%Y%m%dT%H%M%S}" + (f".{captured_at:%f}" if captured_at.microsecond else "")
    return _folder(root, underlying) / f"{captured_at:%Y}" / f"{stamp}Z_{source}.parquet"


def _utc(value: object, name: str) -> datetime:
    if not isinstance(value, datetime) or pd.isna(value) or value.tzinfo is None:
        raise ValueError(f"{name} must be a time with a time zone, got {value!r}")
    value = value.floor("us").to_pydatetime() if isinstance(value, pd.Timestamp) else value
    return value.astimezone(timezone.utc)


def _day(value: object, name: str) -> date:
    if isinstance(value, datetime):
        if value.tzinfo is not None or value.time() != time(0):
            raise ValueError(f"{name} must be a plain date, got {value!r}")
        return value.date()
    if not isinstance(value, date):
        raise ValueError(f"{name} must be a plain date, got {value!r}")
    return value


def _column(values: pd.Series, field: pa.Field) -> pa.Array:
    """One column in its stored type. Missing stays missing; a value that does not fit is an error."""
    cells = [None if pd.isna(v) else v for v in values]
    try:
        if pa.types.is_timestamp(field.type):
            cells = [None if v is None else _utc(v, field.name) for v in cells]
        elif pa.types.is_date(field.type):
            cells = [None if v is None else _day(v, field.name) for v in cells]
        elif pa.types.is_string(field.type):
            if any(v is not None and (not isinstance(v, str) or not v.strip()) for v in cells):
                raise ValueError("expected text that is not blank")
        else:
            if any(isinstance(v, (str, bool, np.bool_)) for v in cells):
                raise ValueError("expected numbers")
            if pa.types.is_integer(field.type):
                if any(v is not None and v != int(v) for v in cells):
                    raise ValueError("expected whole numbers")
                cells = [None if v is None else int(v) for v in cells]
            else:
                cells = [None if v is None else float(v) for v in cells]
        return pa.array(cells, type=field.type)
    except (ValueError, TypeError, OverflowError, pa.ArrowException) as exc:
        raise ValueError(f"column {field.name!r}: {exc}") from exc


def _quote_issues(q: pd.DataFrame) -> list[str]:
    """Names of everything wrong with each quote. A missing value is not an issue, a price without its time is."""
    checks = {}
    for prefix in ("", "underlying_"):
        bid, ask = q[f"{prefix}bid"], q[f"{prefix}ask"]
        checks[f"{prefix}crossed"] = bid > ask
        checks[f"{prefix}bid_negative"] = bid < 0
        checks[f"{prefix}ask_not_positive"] = ask <= 0
        priced = bid.notna() | ask.notna() | (q["underlying_last"].notna() if prefix else False)
        checks[f"{prefix}time_missing"] = priced & q[f"{prefix}quote_time"].isna()
    checks["underlying_last_not_positive"] = q["underlying_last"] <= 0
    checks["iv_not_positive"] = q["iv"] <= 0
    numbers = ["bid", "ask", "underlying_bid", "underlying_ask", "underlying_last"]
    checks["not_finite"] = np.isinf(q[[*numbers, "iv", "delta", "gamma", "theta", "vega"]]).any(axis=1)
    flags = pd.DataFrame(checks)
    return [";".join(flags.columns[row]) for row in flags.to_numpy()]


def _chain_table(
    quotes: pd.DataFrame,
    underlying: str,
    captured_at: datetime,
    source: str,
    exchange_tz: str,
    requested: int,
    unlisted: int,
    theta_unit: str,
    vega_unit: str,
    units_verified: bool,
) -> pa.Table:
    """Check a chain and bring it into the stored form."""
    expected = {f.name for f in SCHEMA} - _CHAIN_FIELDS
    if not quotes.columns.is_unique:
        raise ValueError("the chain has two columns with the same name")
    if unknown := sorted(set(quotes.columns) - expected):
        raise ValueError(f"unknown columns: {unknown}")
    if absent := sorted(expected - _OPTIONAL - set(quotes.columns)):
        raise ValueError(f"missing columns: {absent}; a column may be empty, but it must be there")
    if quotes.empty:
        raise ValueError(f"the chain of {underlying} has no contracts")
    if not isinstance(underlying, str) or not underlying or underlying != underlying.strip():
        raise ValueError(f"underlying must be a symbol without blanks around it, got {underlying!r}")
    if not isinstance(source, str) or not re.fullmatch("[a-z0-9_]+", source):
        raise ValueError(f"source must consist of a-z, 0-9 and _, got {source!r}")
    for name, count in (("contracts_requested", requested), ("contracts_unlisted", unlisted)):
        if not isinstance(count, (int, np.integer)) or isinstance(count, bool) or count < 0:
            raise ValueError(f"{name} must be a whole number, got {count!r}")
    for name, unit, units in (("theta_unit", theta_unit, THETA_UNITS), ("vega_unit", vega_unit, VEGA_UNITS)):
        if unit not in units:
            raise ValueError(f"{name} must be one of {tuple(units)}, got {unit!r}")

    no_value = pd.Series([None] * len(quotes))
    columns = {
        f.name: _column(quotes[f.name] if f.name in quotes else no_value, f) for f in SCHEMA if f.name in expected
    }
    for name in _NEVER_MISSING:
        if columns[name].null_count:
            raise ValueError(f"column {name!r} must not have missing values")
    for name, allowed in _ALLOWED.items():
        if wrong := sorted(set(columns[name].to_pylist()) - {None, *allowed}):
            raise ValueError(f"column {name!r} must be one of {allowed}, got {wrong}")

    q = pa.table(columns).to_pandas()
    if not ((q["strike"] > 0) & np.isfinite(q["strike"]) & (q["multiplier"] > 0)).all():
        raise ValueError("strike and multiplier must be positive")
    priced = q[["underlying_bid", "underlying_ask", "underlying_last"]].notna().any(axis=1)
    if (priced & q["underlying_quote_type"].isna()).any():
        raise ValueError("a price of the underlying needs an underlying_quote_type")
    if (q[["iv", "delta", "gamma", "theta", "vega"]].notna().any(axis=1) & q["iv_basis"].isna()).any():
        raise ValueError("implied volatility and Greeks need an iv_basis")
    for prefix in ("", "underlying_"):
        if (q[f"{prefix}quote_time"].notna() & q[f"{prefix}quote_time_basis"].isna()).any():
            raise ValueError(f"{prefix}quote_time needs a {prefix}quote_time_basis")

    n = len(q)
    greeks = q[["theta", "vega"]].notna().any(axis=1)
    units = "verified" if units_verified else "unverified"
    columns |= {
        "theta": pc.multiply(columns["theta"], THETA_UNITS[theta_unit]),
        "vega": pc.multiply(columns["vega"], VEGA_UNITS[vega_unit]),
        "greek_units": pa.array([units if known else None for known in greeks], _TEXT),
        "quote_delay": pa.array([QUOTE_DELAYS.get(t) for t in columns["quote_type"].to_pylist()], _TEXT),
        "underlying_quote_delay": pa.array(
            [QUOTE_DELAYS.get(t) for t in columns["underlying_quote_type"].to_pylist()], _TEXT
        ),
        "captured_at": pa.array([captured_at] * n, _UTC),
        "session_date": pa.array([captured_at.astimezone(ZoneInfo(exchange_tz)).date()] * n, _DAY),
        "exchange_tz": pa.array([exchange_tz] * n, _TEXT),
        "source": pa.array([source] * n, _TEXT),
        "underlying": pa.array([underlying] * n, _TEXT),
        "quote_issues": pa.array(_quote_issues(q), _TEXT),
        "contracts_requested": pa.array([requested] * n, _INT),
        "contracts_received": pa.array([n] * n, _INT),
        "contracts_unlisted": pa.array([unlisted] * n, _INT),
    }
    # identical rows are stored once
    distinct = pa.table([columns[name] for name in SCHEMA.names], schema=SCHEMA)
    order = ["expiry", "strike", "right", "trading_class", "multiplier"]
    frame = pd.DataFrame({name: distinct[name].to_pylist() for name in SCHEMA.names}, dtype=object)
    frame = frame.loc[~frame.duplicated()].sort_values(order)
    contract = frame[order].assign(strike=frame["strike"].astype(float).round(6))
    if contract.duplicated().any():
        first = contract[contract.duplicated()].iloc[0].to_dict()
        raise ValueError(f"the chain has the same contract twice with different values: {first}")
    received = len(frame)
    if not received + unlisted <= requested:
        without = f" and {unlisted} not listed" if unlisted else ""
        raise ValueError(f"{received} contracts received{without}, but only {requested} requested")
    table = distinct.take(pa.array(frame.index.to_numpy()))
    where = SCHEMA.get_field_index("contracts_received")
    return table.set_column(where, SCHEMA.field(where), pa.array([received] * received, _INT))


def write_chain(
    quotes: pd.DataFrame,
    *,
    underlying: str,
    captured_at: datetime,
    source: str,
    exchange_tz: str,
    contracts_requested: int,
    contracts_unlisted: int = 0,
    theta_unit: str,
    vega_unit: str,
    units_verified: bool,
    root: str | Path | None = None,
) -> Path:
    """Store one chain and return its file.

    ``quotes`` has one row per contract with the fields of ``SCHEMA``, except those given here or
    computed. ``contracts_unlisted`` of the ``contracts_requested`` do not exist according to the source.
    A chain is complete if ``contracts_received`` and ``contracts_unlisted`` add up to
    ``contracts_requested``. Storing the same chain again changes nothing; storing other values under the same
    source, time and underlying is an error, and the first version stays.

    ``theta_unit`` (calendar_day, trading_day or year) and ``vega_unit`` (point or unit, where a unit is
    a volatility change of 1.00) are the units of the source; both Greeks are converted to the stored
    ones. ``units_verified`` says whether these units were checked against an own calculation; the
    column ``greek_units`` passes that on to the reader.
    """
    captured_at = _utc(captured_at, "captured_at")
    table = _chain_table(
        quotes,
        underlying,
        captured_at,
        source,
        exchange_tz,
        contracts_requested,
        contracts_unlisted,
        theta_unit,
        vega_unit,
        units_verified,
    )
    target = _chain_path(data_dir(root), underlying, captured_at, source)
    if target.exists():
        if not _query([target]).equals(table):
            raise ValueError(f"{target} already holds this chain with different values")
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    # a crash leaves at most a .tmp file, which is never read; the rename happens in one step
    draft = target.with_name(f"{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        with open(draft, "wb") as f:
            pq.write_table(table, f, compression="zstd")
            f.flush()
            os.fsync(f.fileno())
        if not _query([draft]).equals(table):
            raise OSError(f"{draft} does not read back as it was written")
        os.replace(draft, target)
    finally:
        draft.unlink(missing_ok=True)
    return target


def _query(files: list[Path], where: str = "true", values: tuple = ()) -> pa.Table:
    """Rows of the given files in the current schema, in a fixed order."""
    # "[" would start a pattern in DuckDB
    names = [str(f).replace("[", "[[]") for f in files]
    with duckdb.connect() as con:
        con.register("no_rows", SCHEMA.empty_table())  # supplies fields that old files do not have
        columns = ", ".join(f'"{name}"' for name in SCHEMA.names)
        table = con.sql(
            f"""SELECT {columns} FROM (
                SELECT * FROM no_rows UNION ALL BY NAME
                SELECT * FROM read_parquet(?, union_by_name = true, hive_partitioning = false)
            ) WHERE {where}
            ORDER BY underlying, captured_at, source, expiry, strike, "right", trading_class, multiplier""",
            params=[names, *values],
        ).to_arrow_table()
    return table.cast(SCHEMA)  # DuckDB returns times in the computer's time zone


def _to_frame(table: pa.Table) -> pd.DataFrame:
    """A DataFrame whose types do not depend on the data or on the pandas version."""
    out = {}
    for field in table.schema:
        column = table[field.name]
        if pa.types.is_integer(field.type):
            out[field.name] = pd.array(column.to_pylist(), dtype="Int64")
        elif pa.types.is_string(field.type):
            out[field.name] = pd.array(column.to_pylist(), dtype="string")
        elif pa.types.is_date(field.type):
            out[field.name] = column.to_numpy().astype("datetime64[s]")
        elif pa.types.is_timestamp(field.type):
            naive = pd.Series(column.cast(pa.timestamp("us")).to_numpy().astype("datetime64[us]"))
            out[field.name] = naive.dt.tz_localize("UTC")
        else:
            out[field.name] = column.to_numpy()
    return pd.DataFrame(out)


def _damaged(files: list[Path]) -> list[Path]:
    bad = []
    for file in files:
        try:
            _query([file])
        except (duckdb.Error, pa.ArrowException):
            bad.append(file)
    return bad


def _read(
    underlying: str,
    start: date | None,
    end: date | None,
    root: str | Path | None,
    quote_types: Iterable[str] | None,
    skip_damaged: bool,
) -> pa.Table:
    types = QUOTE_TYPES if quote_types is None else tuple(quote_types)
    if isinstance(quote_types, str) or not types or set(types) - set(QUOTE_TYPES):
        raise ValueError(f"quote_types must be a list with some of {QUOTE_TYPES}, got {quote_types!r}")
    folder = _folder(data_dir(root), underlying)
    files = sorted(folder.glob("*/*.parquet"))
    if not files:
        raise FileNotFoundError(f"no chains of {underlying} in {folder}")
    first, last = _day(start or date.min, "start"), _day(end or date.max, "end")
    where, values = "session_date BETWEEN ? AND ? AND list_contains(?, quote_type)", (first, last, list(types))
    try:
        return _query(files, where, values)
    except duckdb.Error:
        bad = _damaged(files)
        if not bad:
            raise
        names = ", ".join(str(f) for f in bad)
        good = [f for f in files if f not in bad]
        if not skip_damaged or not good:
            raise OSError(f"damaged files: {names}; move them away or read with skip_damaged=True") from None
        warnings.warn(f"skipped damaged files: {names}", stacklevel=3)
        return _query(good, where, values)


class StoredContract(NamedTuple):
    last_trade_date: date
    trading_class: str
    multiplier: int
    strike: float
    right: str


def stored_contracts(
    underlying: str, source: str, traded_on: date, root: str | Path | None = None
) -> list[StoredContract]:
    """Every contract of a source that was ever stored and whose last trading day is ``traded_on`` or later.

    An empty list if nothing is stored yet. A damaged file is left out and named in a warning; its
    contracts are still found if they are in another file.
    """
    try:
        table = _read(underlying, None, None, root, None, skip_damaged=True)
    except FileNotFoundError:
        return []
    wanted = pc.and_(pc.equal(table["source"], source), pc.greater_equal(table["last_trade_date"], traded_on))
    contracts = table.filter(wanted).group_by(list(StoredContract._fields)).aggregate([])
    return sorted(StoredContract(**row) for row in contracts.select(list(StoredContract._fields)).to_pylist())


def read_chains(
    underlying: str,
    start: date | None = None,
    end: date | None = None,
    root: str | Path | None = None,
    quote_types: Iterable[str] | None = None,
    skip_damaged: bool = False,
) -> pd.DataFrame:
    """Every stored quote of an underlying, with session dates from ``start`` to ``end`` inclusive.

    Times are in UTC. A price may be delayed: ``quote_delay`` says by how much, and
    ``quote_types=["live"]`` reads only live quotes. A damaged file is an error; with
    ``skip_damaged`` it is left out and named in a warning.
    """
    return _to_frame(_read(underlying, start, end, root, quote_types, skip_damaged))


def read_daily(
    underlying: str,
    at: time,
    start: date | None = None,
    end: date | None = None,
    root: str | Path | None = None,
    quote_types: Iterable[str] | None = None,
    skip_damaged: bool = False,
) -> pd.DataFrame:
    """One chain per session date: the one captured closest to ``at``, in the exchange's local time.

    Of two equally close chains the earlier one is taken. ``captured_at`` shows which chain was chosen
    and ``minutes_from_target`` how far it is from ``at`` (negative means earlier). There is no limit
    on that distance, so check it.

    The distance is that of the capture, not of the prices: a delayed chain captured at 15:45 has a
    distance of 0, but its prices are from about 15:30, as ``quote_delay`` shows. By default such a chain
    can win over a live one captured a minute later. With ``quote_types=["live"]`` only live quotes
    are considered, both for choosing the chain and in the result.
    """
    if not isinstance(at, time) or at.tzinfo is not None:
        raise ValueError("at must be a time of day without a time zone; it is the exchange's local time")
    table = _read(underlying, start, end, root, quote_types, skip_damaged)
    chains = table.select(["session_date", "captured_at", "source", "exchange_tz"]).group_by(
        ["session_date", "captured_at", "source", "exchange_tz"]
    )
    best: dict[date, tuple] = {}
    for chain in chains.aggregate([]).to_pylist():
        target = datetime.combine(chain["session_date"], at, tzinfo=ZoneInfo(chain["exchange_tz"]))
        minutes = (chain["captured_at"] - target.astimezone(timezone.utc)).total_seconds() / 60
        rank = (abs(minutes), chain["captured_at"], chain["source"], minutes)
        if chain["session_date"] not in best or rank < best[chain["session_date"]]:
            best[chain["session_date"]] = rank
    frame = _to_frame(table)
    chosen = pd.Series(list(zip(frame["captured_at"], frame["source"], strict=True)), index=frame.index, dtype=object)
    wanted = {(pd.Timestamp(when), source): minutes for _, when, source, minutes in best.values()}
    frame["minutes_from_target"] = chosen.map(wanted).astype(float)
    return frame[frame["minutes_from_target"].notna()].reset_index(drop=True)
