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
from datetime import date, datetime, time, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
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
        ("theta", _NUM),
        ("vega", _NUM),
        ("iv_basis", _TEXT),  # the option price behind iv and the Greeks
        ("open_interest", _INT),
        # often unknown
        ("volume", _INT),
        ("contract_id", _INT),
        ("exercise_style", _TEXT),
        ("settlement", _TEXT),
        ("last_trade_date", _DAY),
    ]
)

KEY = ["source", "captured_at", "underlying", "expiry", "strike", "right", "trading_class", "multiplier"]

# set by write_chain, not by the caller's table
_CHAIN_FIELDS = {
    "captured_at", "session_date", "exchange_tz", "source", "contracts_requested", "contracts_received",
    "underlying", "quote_issues",
}  # fmt: skip
_OPTIONAL = {"volume", "contract_id", "exercise_style", "settlement", "last_trade_date"}
_NEVER_MISSING = ["expiry", "strike", "right", "multiplier", "trading_class", "currency", "quote_type"]
QUOTE_TYPES = ("live", "frozen", "delayed", "delayed_frozen")
_ALLOWED = {
    "right": ("C", "P"),
    "quote_type": QUOTE_TYPES,
    "underlying_quote_type": QUOTE_TYPES,
    "iv_basis": ("bid", "ask", "last", "model"),
    "exercise_style": ("american", "european"),
    "settlement": ("AM", "PM"),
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
    """Names of everything wrong with each quote. A missing value is not an issue."""
    checks = {}
    for prefix in ("", "underlying_"):
        bid, ask = q[f"{prefix}bid"], q[f"{prefix}ask"]
        checks[f"{prefix}crossed"] = bid > ask
        checks[f"{prefix}bid_negative"] = bid < 0
        checks[f"{prefix}ask_not_positive"] = ask <= 0
    checks["underlying_last_not_positive"] = q["underlying_last"] <= 0
    checks["iv_not_positive"] = q["iv"] <= 0
    numbers = ["bid", "ask", "underlying_bid", "underlying_ask", "underlying_last"]
    checks["not_finite"] = np.isinf(q[[*numbers, "iv", "delta", "gamma", "theta", "vega"]]).any(axis=1)
    flags = pd.DataFrame(checks)
    return [";".join(flags.columns[row]) for row in flags.to_numpy()]


def _chain_table(
    quotes: pd.DataFrame, underlying: str, captured_at: datetime, source: str, exchange_tz: str, requested: int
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

    n = len(q)
    columns |= {
        "captured_at": pa.array([captured_at] * n, _UTC),
        "session_date": pa.array([captured_at.astimezone(ZoneInfo(exchange_tz)).date()] * n, _DAY),
        "exchange_tz": pa.array([exchange_tz] * n, _TEXT),
        "source": pa.array([source] * n, _TEXT),
        "underlying": pa.array([underlying] * n, _TEXT),
        "quote_issues": pa.array(_quote_issues(q), _TEXT),
        "contracts_requested": pa.array([requested] * n, _INT),
        "contracts_received": pa.array([n] * n, _INT),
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
    if not received <= requested:
        raise ValueError(f"{received} contracts received, but only {requested} requested")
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
    root: str | Path | None = None,
) -> Path:
    """Store one chain and return its file.

    ``quotes`` has one row per contract with the fields of ``SCHEMA``, except those given here or
    computed. Compare ``contracts_received`` with ``contracts_requested`` to see whether a chain is
    complete. Storing the same chain again changes nothing; storing other values under the same
    source, time and underlying is an error, and the first version stays.
    """
    captured_at = _utc(captured_at, "captured_at")
    table = _chain_table(quotes, underlying, captured_at, source, exchange_tz, contracts_requested)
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


def _read(underlying: str, start: date | None, end: date | None, root: str | Path | None) -> pa.Table:
    folder = _folder(data_dir(root), underlying)
    files = sorted(folder.glob("*/*.parquet"))
    if not files:
        raise FileNotFoundError(f"no chains of {underlying} in {folder}")
    first, last = _day(start or date.min, "start"), _day(end or date.max, "end")
    return _query(files, "session_date BETWEEN ? AND ?", (first, last))


def read_chains(
    underlying: str, start: date | None = None, end: date | None = None, root: str | Path | None = None
) -> pd.DataFrame:
    """Every stored quote of an underlying, with session dates from ``start`` to ``end`` inclusive.

    Times are in UTC. Look at ``quote_type`` before using a price: it may be delayed.
    """
    return _to_frame(_read(underlying, start, end, root))


def read_daily(
    underlying: str,
    at: time,
    start: date | None = None,
    end: date | None = None,
    root: str | Path | None = None,
) -> pd.DataFrame:
    """One chain per session date: the one captured closest to ``at``, in the exchange's local time.

    Of two equally close chains the earlier one is taken. ``captured_at`` shows which chain was chosen
    and ``minutes_from_target`` how far it is from ``at`` (negative means earlier). There is no limit
    on that distance, so check it.
    """
    if not isinstance(at, time) or at.tzinfo is not None:
        raise ValueError("at must be a time of day without a time zone; it is the exchange's local time")
    table = _read(underlying, start, end, root)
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
