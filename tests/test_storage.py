"""Option chain storage. All chains are synthetic; every test writes to a temporary folder."""

import os
from datetime import date, datetime, time, timedelta, timezone
from itertools import product
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from quantdesk import storage

NEW_YORK = ZoneInfo("America/New_York")
WHEN = datetime(2026, 12, 24, 15, 45, tzinfo=NEW_YORK)  # 20:45 UTC


def chain(**changes) -> pd.DataFrame:
    """Four contracts; every field has a value of its own, and the last contract has gaps."""
    t = WHEN + timedelta(seconds=30)
    rows = {
        "underlying_bid": [None] * 4,
        "underlying_ask": [None] * 4,
        "underlying_last": [6001.5, 6001.5, 6001.75, 6002.0],
        "underlying_quote_type": ["live"] * 4,
        "underlying_quote_time": [t, t, t + timedelta(seconds=60), t + timedelta(seconds=120)],
        "expiry": [date(2027, 1, 15)] * 4,
        "strike": [5900.0, 5900.0, 6000.0, 6000.0],
        "right": ["C", "P", "C", "P"],
        "multiplier": [100] * 4,
        "trading_class": ["SPX", "SPX", "SPX", "SPXW"],
        "currency": ["USD"] * 4,
        "bid": [150.1, 40.2, 90.3, None],
        "ask": [151.1, 41.2, 91.3, None],
        "bid_size": [10, 11, 12, None],
        "ask_size": [20, 21, 22, 0],
        "quote_type": ["live", "frozen", "delayed", "delayed_frozen"],
        "quote_time": [t + timedelta(seconds=1), t, t + timedelta(microseconds=5), None],
        "iv": [0.151, 0.152, 0.153, None],
        "delta": [0.61, -0.39, 0.51, None],
        "gamma": [0.001, 0.002, 0.003, None],
        "theta": [-1.1, -1.2, -1.3, None],
        "vega": [5.1, 5.2, 5.3, None],
        "iv_basis": ["bid", "ask", "model", None],
        "open_interest": [1000, 0, 3000, None],
        "volume": [7, 0, None, None],
        "contract_id": [2**40, 2, 3, None],
        "exercise_style": ["european", "european", "american", None],
        "settlement": ["AM", "AM", "PM", None],
        "last_trade_date": [date(2027, 1, 14), date(2027, 1, 14), date(2027, 1, 15), None],
        "quote_time_basis": ["exchange", "received", "received", None],
        "underlying_quote_time_basis": ["received", "received", "exchange", "received"],
        "iv_underlying_price": [6001.25, 6001.5, 6001.7, None],
    }
    return pd.DataFrame({**rows, **changes})


def write(root, quotes=None, **changes) -> Path:
    given = dict(underlying="SPX", captured_at=WHEN, source="ibkr", exchange_tz="America/New_York",
                 contracts_requested=4, theta_unit="calendar_day", vega_unit="point", units_verified=True)
    return storage.write_chain(chain() if quotes is None else quotes, root=root, **{**given, **changes})


def files(root) -> list[Path]:
    return sorted(p for p in Path(root).rglob("*") if p.is_file())


# --- 1 and 2: every field comes back with its value, type and time zone


def test_round_trip_keeps_values_types_and_time_zone(tmp_path):
    write(tmp_path)
    got = storage.read_chains("SPX", root=tmp_path)
    assert list(got.columns) == storage.SCHEMA.names
    expected = chain()
    for name in expected:
        for a, b in zip(expected[name], got[name], strict=True):
            if pd.isna(a):
                assert pd.isna(b), name
            elif isinstance(a, date) and not isinstance(a, datetime):
                assert b == pd.Timestamp(a), name
            else:
                assert a == b, name
    fixed = {"underlying": "SPX", "source": "ibkr", "exchange_tz": "America/New_York", "contracts_requested": 4,
             "contracts_received": 4, "quote_issues": "", "session_date": pd.Timestamp("2026-12-24"),
             "captured_at": pd.Timestamp("2026-12-24 20:45", tz="UTC"), "underlying_quote_delay": "none",
             "contracts_unlisted": 0}  # fmt: skip
    for name, value in fixed.items():
        assert (got[name] == value).all(), name
    assert got["quote_delay"].to_list() == ["none", "since the close", "15-20 min", "since the close"]
    assert got["greek_units"].to_list()[:3] == ["verified"] * 3 and pd.isna(got["greek_units"][3])
    assert set(expected) | set(fixed) | {"quote_delay", "greek_units"} == set(got)


def test_types_do_not_depend_on_the_data(tmp_path):
    """A chain full of gaps and an empty selection have the same column types as a full chain."""
    gaps = chain()
    keep = {"underlying_last", "underlying_quote_type", "expiry", "strike", "right", "multiplier", "trading_class",
            "currency", "quote_type"}  # fmt: skip
    gaps[[c for c in gaps if c not in keep]] = None
    write(tmp_path)
    write(tmp_path, gaps, underlying="GAPS")
    full = storage.read_chains("SPX", root=tmp_path).dtypes.astype(str)
    assert full.equals(storage.read_chains("GAPS", root=tmp_path).dtypes.astype(str))
    assert full.equals(storage.read_chains("SPX", start=date(2030, 1, 1), root=tmp_path).dtypes.astype(str))
    kinds = {"captured_at": "datetime64[us, UTC]", "quote_time": "datetime64[us, UTC]", "bid": "float64",
             "iv": "float64", "bid_size": "Int64", "open_interest": "Int64", "contract_id": "Int64",
             "expiry": "datetime64[s]", "session_date": "datetime64[s]", "quote_type": "string"}  # fmt: skip
    assert full[list(kinds)].to_dict() == kinds


def test_stored_schema_is_fixed():
    """Data written today must be readable in a year: extend this list, never change an entry."""
    utc, text, day, whole, number = "timestamp[us, tz=UTC]", "string", "date32[day]", "int64", "double"
    assert {f.name: str(f.type) for f in storage.SCHEMA} == {
        "captured_at": utc, "session_date": day, "exchange_tz": text, "source": text, "contracts_requested": whole,
        "contracts_received": whole, "underlying": text, "underlying_bid": number, "underlying_ask": number,
        "underlying_last": number, "underlying_quote_type": text, "underlying_quote_time": utc, "expiry": day,
        "strike": number, "right": text, "multiplier": whole, "trading_class": text, "currency": text, "bid": number,
        "ask": number, "bid_size": whole, "ask_size": whole, "quote_type": text, "quote_time": utc,
        "quote_issues": text, "iv": number, "delta": number, "gamma": number, "theta": number, "vega": number,
        "iv_basis": text, "open_interest": whole, "volume": whole, "contract_id": whole, "exercise_style": text,
        "settlement": text, "last_trade_date": day, "quote_time_basis": text, "underlying_quote_time_basis": text,
        "quote_delay": text, "underlying_quote_delay": text, "greek_units": text, "contracts_unlisted": whole,
        "iv_underlying_price": number,
    }  # fmt: skip


def test_file_is_plain_parquet_in_the_documented_place(tmp_path):
    path = write(tmp_path)
    assert path == tmp_path / "option_chains" / "v1" / "SPX" / "2026" / "20261224T204500Z_ibkr.parquet"
    assert pq.ParquetFile(path).read().schema.equals(storage.SCHEMA)


# --- time zones


def test_evening_in_new_york_belongs_to_that_day(tmp_path):
    """20:30 in New York is already the next day in UTC and in Istanbul."""
    evening = datetime(2026, 12, 24, 20, 30, tzinfo=NEW_YORK)
    write(tmp_path, captured_at=evening.astimezone(ZoneInfo("Europe/Istanbul")))
    got = storage.read_chains("SPX", root=tmp_path)
    assert (got["session_date"] == pd.Timestamp("2026-12-24")).all()
    assert (got["captured_at"] == pd.Timestamp("2026-12-25 01:30", tz="UTC")).all()


def test_session_date_follows_the_exchange_not_new_york(tmp_path):
    """23:30 UTC on Thursday is Friday morning in Tokyo."""
    late = datetime(2026, 12, 24, 23, 30, tzinfo=timezone.utc)
    write(tmp_path, captured_at=late, exchange_tz="Asia/Tokyo")
    assert (storage.read_chains("SPX", root=tmp_path)["session_date"] == pd.Timestamp("2026-12-25")).all()


@pytest.mark.skipif(not hasattr(__import__("time"), "tzset"), reason="the process time zone cannot be set on Windows")
def test_the_computer_time_zone_does_not_matter(tmp_path, monkeypatch):
    import time as clock

    write(tmp_path)
    before = storage.read_chains("SPX", root=tmp_path)
    monkeypatch.setenv("TZ", "Asia/Tokyo")
    clock.tzset()
    try:
        write(tmp_path)  # still the same chain
        pd.testing.assert_frame_equal(storage.read_chains("SPX", root=tmp_path), before)
    finally:
        monkeypatch.undo()
        clock.tzset()


def test_times_without_a_zone_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="time zone"):
        write(tmp_path, captured_at=datetime(2026, 12, 24, 20, 45))
    for name in ("quote_time", "underlying_quote_time"):
        with pytest.raises(ValueError, match=f"{name}.*time zone"):
            write(tmp_path, chain(**{name: pd.Timestamp("2026-12-24 20:45")}))
    assert files(tmp_path) == []


@pytest.mark.parametrize("bad", [pd.Timestamp("2027-01-15", tz="UTC"), pd.Timestamp("2027-01-15 09:30"), "2027-01-15"])
def test_an_expiry_must_be_a_plain_date(tmp_path, bad):
    with pytest.raises(ValueError, match="expiry.*plain date"):
        write(tmp_path, chain(expiry=[bad] * 4))


def test_a_date_at_midnight_is_a_date(tmp_path):
    """pandas has no plain dates, so a date column often holds midnights."""
    write(tmp_path, chain(expiry=pd.Timestamp("2027-01-15")))
    assert (storage.read_chains("SPX", root=tmp_path)["expiry"] == pd.Timestamp("2027-01-15")).all()


# --- 3: no duplicates, and an interrupted write harms nothing


def test_storing_the_same_chain_again_changes_nothing(tmp_path):
    path = write(tmp_path)
    content, changed = path.read_bytes(), path.stat().st_mtime_ns
    assert write(tmp_path, chain().sample(frac=1, random_state=1)) == path  # another row order
    assert path.read_bytes() == content and path.stat().st_mtime_ns == changed
    assert files(tmp_path) == [path]
    assert len(storage.read_chains("SPX", root=tmp_path)) == 4


def test_repeated_rows_are_stored_once(tmp_path):
    write(tmp_path, pd.concat([chain(), chain().iloc[[3, 0]]]))
    got = storage.read_chains("SPX", root=tmp_path)
    assert len(got) == 4 and (got["contracts_received"] == 4).all()


def test_other_values_for_a_stored_chain_are_an_error(tmp_path):
    path = write(tmp_path)
    content = path.read_bytes()
    for other in (chain(bid=[150.2, 40.2, 90.3, None]), chain().iloc[:3], chain(iv=[0.151, 0.152, None, None])):
        with pytest.raises(ValueError, match="different values"):
            write(tmp_path, other)
    with pytest.raises(ValueError, match="different values"):
        write(tmp_path, contracts_requested=5)
    assert path.read_bytes() == content and files(tmp_path) == [path]


def test_one_contract_with_two_prices_is_an_error(tmp_path):
    twice = pd.concat([chain(), chain().iloc[[0]].assign(bid=1.0)])
    with pytest.raises(ValueError, match="twice"):
        write(tmp_path, twice, contracts_requested=5)


@pytest.mark.parametrize(
    "change",
    [
        {"trading_class": "SPXW"},
        {"multiplier": 10},
        {"right": "P"},
        {"strike": 5905.0},
        {"strike": 5900.5},
        {"expiry": date(2027, 1, 16)},
    ],
)
def test_contracts_that_differ_in_one_term_are_different(tmp_path, change):
    one = chain().iloc[[0]]
    write(tmp_path, pd.concat([one, one.assign(**change)]))
    assert len(storage.read_chains("SPX", root=tmp_path)) == 2


@pytest.mark.parametrize(
    "change",
    [{"captured_at": WHEN + timedelta(microseconds=1)}, {"captured_at": WHEN + timedelta(seconds=1)}, {"source": "x"}],
)
def test_another_time_or_source_is_another_chain(tmp_path, change):
    write(tmp_path)
    write(tmp_path, **change)
    assert len(storage.read_chains("SPX", root=tmp_path)) == 8


@pytest.mark.parametrize("step", ["write", "sync", "rename"])
def test_an_interrupted_write_leaves_the_stored_data_alone(tmp_path, monkeypatch, step):
    old = write(tmp_path)
    content = old.read_bytes()
    later = WHEN + timedelta(days=1)

    def half_written(table, f, **kwargs):
        f.write(b"PAR1 half a file")
        raise KeyboardInterrupt

    def stop(*args):
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        target, name, fake = {
            "write": (storage.pq, "write_table", half_written),
            "sync": (storage.os, "fsync", stop),
            "rename": (storage.os, "replace", stop),
        }[step]
        m.setattr(target, name, fake)
        with pytest.raises(KeyboardInterrupt):
            write(tmp_path, captured_at=later)
    assert old.read_bytes() == content and files(tmp_path) == [old]
    write(tmp_path, captured_at=later)  # the next attempt works
    assert len(storage.read_chains("SPX", root=tmp_path)) == 8


def test_leftovers_of_a_crash_are_not_read(tmp_path):
    """Power loss can leave a draft behind that no program had the chance to delete."""
    path = write(tmp_path)
    path.with_name("20261225T204500Z_ibkr.parquet.0a1b.tmp").write_bytes(b"PAR1 half a file")
    assert len(storage.read_chains("SPX", root=tmp_path)) == 4


def test_the_final_name_appears_only_with_complete_content(tmp_path, monkeypatch):
    seen = []
    real = os.replace

    def watch(draft, target):
        seen.append((Path(target).exists(), Path(draft).suffix, len(pq.ParquetFile(draft).read())))
        real(draft, target)

    monkeypatch.setattr(storage.os, "replace", watch)
    write(tmp_path)
    assert seen == [(False, ".tmp", 4)]  # .tmp files are never read


def test_a_file_that_does_not_read_back_is_not_kept(tmp_path, monkeypatch):
    """A disk that loses data must be noticed on the day itself, not months later."""
    real = pq.write_table
    monkeypatch.setattr(storage.pq, "write_table", lambda table, f, **kw: real(table.slice(0, 3), f, **kw))
    with pytest.raises(OSError, match="read back"):
        write(tmp_path)
    assert files(tmp_path) == []


# --- 4: missing stays missing, bad quotes are named


def test_missing_is_not_zero(tmp_path):
    """The third contract has a true zero where the fourth has nothing."""
    write(tmp_path, chain(open_interest=[1, 1, 0, None], bid=[1.0, 1.0, 0.0, None], delta=[0.5, -0.5, 0.0, None]))
    got = storage.read_chains("SPX", root=tmp_path)
    zero, gap = got[got["trading_class"] == "SPX"].iloc[-1], got[got["trading_class"] == "SPXW"].iloc[0]
    for name in ("open_interest", "bid", "delta"):
        assert zero[name] == 0 and pd.isna(gap[name]), name
    raw = pq.ParquetFile(files(tmp_path)[0]).read()
    assert raw["iv"].null_count == 1 and raw["bid_size"].null_count == 1 and raw["quote_time"].null_count == 1


@pytest.mark.parametrize("empty", [None, np.nan, pd.NA, pd.NaT])
def test_every_kind_of_missing_value_is_stored_as_missing(tmp_path, empty):
    names = ["bid", "ask", "bid_size", "iv", "open_interest", "volume", "quote_time", "settlement", "last_trade_date"]
    write(tmp_path, chain(**{name: pd.Series([empty] * 4, dtype=object) for name in names}))
    got = storage.read_chains("SPX", root=tmp_path)
    assert got[names].isna().all().all() and (got["quote_issues"] == "").all()


@pytest.mark.parametrize(
    "change, issues",
    [
        ({"bid": 2.0, "ask": 1.0}, "crossed"),
        ({"bid": 1.0, "ask": 1.0}, ""),  # locked, but possible
        ({"bid": 0.0, "ask": 0.05}, ""),  # nobody bids for a worthless option
        ({"bid": 0.0, "ask": 0.0}, "ask_not_positive"),
        ({"bid": None, "ask": 0.0}, "ask_not_positive"),
        ({"bid": -1.0, "ask": -1.0}, "bid_negative;ask_not_positive"),
        ({"bid": 1.0, "ask": -1.0}, "crossed;ask_not_positive"),
        ({"bid": -1.0, "ask": None}, "bid_negative"),
        ({"iv": 0.0}, "iv_not_positive"),
        ({"ask": np.inf}, "not_finite"),
        ({"iv": np.inf}, "not_finite"),
        ({"delta": -np.inf}, "not_finite"),
        ({"gamma": np.inf}, "not_finite"),
        ({"theta": -np.inf}, "not_finite"),
        ({"vega": np.inf}, "not_finite"),
        ({"quote_time": None}, "time_missing"),
        ({"quote_time": None, "ask": None}, "time_missing"),
        ({"quote_time": None, "bid": None}, "time_missing"),
        ({"quote_time": None, "bid": None, "ask": None}, ""),  # no price, so no time to miss
        ({"underlying_quote_time": None}, "underlying_time_missing"),
        ({"underlying_quote_time": None, "underlying_last": None, "underlying_ask": 1.0}, "underlying_time_missing"),
        ({"underlying_quote_time": None, "underlying_last": None}, ""),
        ({"underlying_bid": 11.0, "underlying_ask": 10.0}, "underlying_crossed"),
        ({"underlying_bid": -1.0, "underlying_ask": 0.0}, "underlying_bid_negative;underlying_ask_not_positive"),
        ({"underlying_last": 0.0}, "underlying_last_not_positive"),
    ],
)
def test_bad_quotes_are_kept_and_named(tmp_path, change, issues):
    quotes = chain().astype(object)
    for name, value in change.items():
        quotes.loc[1, name] = value
    write(tmp_path, quotes)
    got = storage.read_chains("SPX", root=tmp_path).set_index(["strike", "right"])
    row = got.loc[(5900.0, "P")]
    assert row["quote_issues"] == issues
    assert len(got) == 4 and (got.drop((5900.0, "P"))["quote_issues"] == "").all()
    for name, value in change.items():
        assert pd.isna(row[name]) if value is None else row[name] == value


# --- delayed is never taken for live


@pytest.mark.parametrize("bad", [None, "Live", "realtime", "", 1])
def test_quote_type_is_required_and_known(tmp_path, bad):
    with pytest.raises(ValueError, match="quote_type"):
        write(tmp_path, chain(quote_type=["live", "live", "live", bad]))
    if bad is not None:
        with pytest.raises(ValueError, match="underlying_quote_type"):
            write(tmp_path, chain(underlying_quote_type=["live", "live", "live", bad]))
    assert files(tmp_path) == []


def test_underlying_price_needs_its_own_quote_type(tmp_path):
    with pytest.raises(ValueError, match="needs an underlying_quote_type"):
        write(tmp_path, chain(underlying_quote_type=None))
    write(tmp_path, chain(underlying_quote_type=None, underlying_last=None))  # nothing to describe


def test_greeks_need_the_price_they_come_from(tmp_path):
    with pytest.raises(ValueError, match="iv_basis"):
        write(tmp_path, chain(iv_basis=None))
    with pytest.raises(ValueError, match="iv_basis"):
        write(tmp_path, chain(iv_basis=None, iv=None))  # the Greeks alone need it too


# --- wrong tables are refused as a whole


@pytest.mark.parametrize("name", ["expiry", "strike", "right", "multiplier", "trading_class", "currency"])
def test_contract_terms_must_be_known(tmp_path, name):
    quotes = chain().astype(object)
    quotes.loc[2, name] = None
    with pytest.raises(ValueError, match=name):
        write(tmp_path, quotes)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"right": "call"}, "column 'right' must be one of"),
        ({"strike": 0.0}, "strike"),
        ({"strike": np.inf}, "strike"),
        ({"multiplier": -100}, "multiplier"),
        ({"bid": "1.5"}, "bid"),
        ({"bid_size": 1.5}, "bid_size"),
        ({"settlement": "am"}, "settlement"),
        ({"exercise_style": "bermudan"}, "exercise_style"),
        ({"iv_basis": "mid"}, "iv_basis"),
        ({"trading_class": " "}, "trading_class"),
        ({"quote_time_basis": "sent"}, "column 'quote_time_basis' must be one of"),
        ({"underlying_quote_time_basis": "sent"}, "column 'underlying_quote_time_basis' must be one of"),
        ({"quote_time_basis": None}, "quote_time needs a quote_time_basis"),
        ({"underlying_quote_time_basis": None}, "underlying_quote_time needs a"),
    ],
)
def test_values_of_the_wrong_kind_are_refused(tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        write(tmp_path, chain(**change))
    assert files(tmp_path) == []


def test_columns_must_match_the_schema(tmp_path):
    with pytest.raises(ValueError, match=r"unknown columns: \['implied_vol'\]"):
        write(tmp_path, chain(implied_vol=0.2))
    with pytest.raises(ValueError, match="unknown columns.*session_date"):
        write(tmp_path, chain(session_date=date(2026, 12, 24)))
    with pytest.raises(ValueError, match=r"missing columns: \['iv'\]"):
        write(tmp_path, chain().drop(columns="iv"))
    with pytest.raises(ValueError, match="same name"):
        write(tmp_path, pd.concat([chain(), chain()[["bid"]]], axis=1))


@pytest.mark.parametrize("theta, theta_factor", [("calendar_day", 1), ("trading_day", 252 / 365), ("year", 1 / 365)])
@pytest.mark.parametrize("vega, vega_factor", [("point", 1), ("unit", 0.01)])
def test_greeks_are_stored_in_one_unit(tmp_path, theta, theta_factor, vega, vega_factor):
    """A year holds 365 calendar days and about 252 trading days; a volatility of 1 is 100 points."""
    write(tmp_path, theta_unit=theta, vega_unit=vega)
    got = storage.read_chains("SPX", root=tmp_path)
    np.testing.assert_allclose(got["theta"][:3], np.array([-1.1, -1.2, -1.3]) * theta_factor)
    np.testing.assert_allclose(got["vega"][:3], np.array([5.1, 5.2, 5.3]) * vega_factor)
    assert pd.isna(got["theta"][3]) and got["delta"][0] == 0.61


def test_units_must_be_known_and_unchecked_ones_are_visible(tmp_path):
    for change in ({"theta_unit": "day"}, {"vega_unit": None}):
        with pytest.raises(ValueError, match=next(iter(change))):
            write(tmp_path, **change)
    write(tmp_path, units_verified=False)
    assert storage.read_chains("SPX", root=tmp_path)["greek_units"].to_list()[:3] == ["unverified"] * 3


@pytest.mark.parametrize("absent, marked", [(["theta"], True), (["vega"], True), (["theta", "vega"], False)])
def test_units_are_marked_wherever_a_greek_with_a_unit_is(tmp_path, absent, marked):
    write(tmp_path, chain(**{name: [None] * 4 for name in absent}))
    assert storage.read_chains("SPX", root=tmp_path)["greek_units"].notna().to_list() == [marked] * 3 + [False]


def test_optional_columns_may_be_absent(tmp_path):
    names = ["volume", "contract_id", "exercise_style", "settlement", "last_trade_date", "iv_underlying_price"]
    write(tmp_path, chain().drop(columns=names))
    assert storage.read_chains("SPX", root=tmp_path)[names].isna().all().all()


def test_incomplete_chain_is_visible(tmp_path):
    write(tmp_path, contracts_requested=500)
    got = storage.read_chains("SPX", root=tmp_path)
    assert (got["contracts_requested"] == 500).all() and (got["contracts_received"] == 4).all()
    write(tmp_path, underlying="C", contracts_requested=500, contracts_unlisted=496)
    assert (storage.read_chains("C", root=tmp_path)["contracts_unlisted"] == 496).all()
    with pytest.raises(ValueError, match="4 contracts received and 497 not listed, but only 500 requested"):
        write(tmp_path, underlying="B", contracts_requested=500, contracts_unlisted=497)
    with pytest.raises(ValueError, match="contracts_unlisted must be"):
        write(tmp_path, underlying="B", contracts_unlisted=-1)
    with pytest.raises(ValueError, match="4 contracts received, but only 3 requested"):
        write(tmp_path, underlying="B", contracts_requested=3)
    for wrong in (4.5, 4.0, None, True, "4"):
        with pytest.raises(ValueError, match="contracts_requested must be a whole number"):
            write(tmp_path, underlying="B", contracts_requested=wrong)
    with pytest.raises(ValueError, match="no contracts"):
        write(tmp_path, chain().iloc[:0], underlying="B")


@pytest.mark.parametrize("change", [{"underlying": ""}, {"underlying": "SPX "}, {"source": "a/b"}, {"source": "IBKR"}])
def test_names_of_chain_and_source_are_checked(tmp_path, change):
    with pytest.raises(ValueError, match=next(iter(change))):
        write(tmp_path, **change)


# --- 5: the data folder


def test_folder_comes_from_the_argument_or_the_environment(tmp_path, monkeypatch):
    monkeypatch.delenv(storage.ENV_VAR, raising=False)
    with pytest.raises(ValueError, match="QUANTDESK_DATA_DIR"):
        write(None)
    monkeypatch.setenv(storage.ENV_VAR, " ")
    with pytest.raises(ValueError, match="QUANTDESK_DATA_DIR"):
        storage.data_dir()
    monkeypatch.setenv(storage.ENV_VAR, str(tmp_path / "env"))
    assert write(None).is_relative_to(tmp_path / "env")
    assert write(tmp_path / "arg").is_relative_to(tmp_path / "arg")


@pytest.mark.parametrize("git", ["folder", "file"])
def test_folder_inside_a_repository_is_refused(tmp_path, monkeypatch, git):
    """A worktree has a .git file instead of a folder."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".git").mkdir() if git == "folder" else (repo / ".git").write_text("gitdir: elsewhere")
    for folder in (repo, repo / "a" / "b"):
        with pytest.raises(ValueError, match="inside the git repository"):
            write(folder)
    monkeypatch.chdir(repo)
    with pytest.raises(ValueError, match="inside the git repository"):
        write("data")
    with pytest.raises(ValueError, match="inside the git repository"):
        write(repo / "data" / ".." / "data")
    assert write(repo / ".." / "outside").is_relative_to(tmp_path / "outside")


def test_link_into_a_repository_is_refused(tmp_path):
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    link = tmp_path / "link"
    try:
        link.symlink_to(repo, target_is_directory=True)
    except OSError:
        pytest.skip("this account may not create links")
    with pytest.raises(ValueError, match="inside the git repository"):
        write(link)


@pytest.mark.parametrize("name", ["Örnek, Klasör/4) Quant/data", "ığüşöç İ/bid=1/[a] {b} 'c' %41 #;&", "期权"])
def test_unusual_folder_names(tmp_path, name):
    root = tmp_path / name
    decoy = tmp_path / name.replace("[a]", "a")  # what "[a]" would mean as a pattern
    if decoy != root:
        write(decoy, contracts_requested=99)
    write(root, contracts_requested=9)
    write(root, contracts_requested=9)
    got = storage.read_chains("SPX", root=root)
    assert len(got) == 4 and (got["contracts_requested"] == 9).all()
    assert got["bid"].to_list()[:3] == [150.1, 40.2, 90.3]


NAMES = ["BRK/B", "BRK B", "BRK.B", "BRK%2FB", "brk/b", "^SPX", "CON", "con", "NUL", "COM1", "AUX.", "..", "A:B", "A*",
         "Ş", "ES=F", "-"]  # fmt: skip


def test_any_underlying_gets_its_own_safe_folder(tmp_path):
    for i, name in enumerate(NAMES):
        write(tmp_path, underlying=name, contracts_requested=10 + i)
    for i, name in enumerate(NAMES):
        got = storage.read_chains(name, root=tmp_path)
        assert len(got) == 4 and (got["underlying"] == name).all() and (got["contracts_requested"] == 10 + i).all()
    folders = [p.name for p in (tmp_path / "option_chains" / "v1").iterdir()]
    assert len({f.upper() for f in folders}) == len(NAMES)  # Windows does not tell a from A
    reserved = {"CON", "PRN", "AUX", "NUL", "COM1", "LPT1"}
    for folder in folders:
        assert not set(folder) & set('<>:"/\\|?*. ') and folder.upper() not in reserved
    assert {"BRK%2FB", "%43ON"} <= set(folders)


# --- 6: files written before a field was added


def without(path: Path, *names: str) -> None:
    """Rewrite a stored file as an older version of the package would have written it."""
    pq.write_table(pq.ParquetFile(path).read().drop_columns(list(names)), path)


def test_old_files_stay_readable_after_a_new_field(tmp_path):
    old = write(tmp_path)
    without(old, "settlement", "volume")
    alone = storage.read_chains("SPX", root=tmp_path)
    write(tmp_path, captured_at=WHEN + timedelta(days=1))
    both = storage.read_chains("SPX", root=tmp_path)
    for got in (alone, both.iloc[:4]):
        assert got["settlement"].isna().all() and got["volume"].isna().all()
        assert got["bid"].to_list()[:3] == [150.1, 40.2, 90.3]
    assert both.iloc[4:]["settlement"].to_list()[:3] == ["AM", "AM", "PM"]
    assert list(both.columns) == storage.SCHEMA.names and both.dtypes.equals(alone.dtypes)


def test_adding_a_field_to_the_schema(tmp_path, monkeypatch):
    """The real case: today's files, read by a future version with one more field."""
    write(tmp_path)
    today = storage.read_chains("SPX", root=tmp_path)
    monkeypatch.setattr(storage, "SCHEMA", storage.SCHEMA.append(pa.field("rho", pa.float64())))
    got = storage.read_chains("SPX", root=tmp_path)
    assert got["rho"].isna().all()
    pd.testing.assert_frame_equal(got.drop(columns="rho"), today)
    write(tmp_path, chain(rho=[0.1, 0.2, 0.3, None]), captured_at=WHEN + timedelta(days=1))
    assert storage.read_chains("SPX", root=tmp_path)["rho"].count() == 3


# --- reading


def test_read_by_session_date(tmp_path):
    for day in range(4):
        write(tmp_path, captured_at=WHEN + timedelta(days=day))
    write(tmp_path, underlying="NDX")

    def days(**kwargs):
        got = storage.read_chains("SPX", root=tmp_path, **kwargs)
        assert (got["underlying"] == "SPX").all() and got["captured_at"].is_monotonic_increasing
        return sorted(got["session_date"].dt.day.unique())

    assert days() == [24, 25, 26, 27]
    assert days(start=date(2026, 12, 25), end=date(2026, 12, 26)) == [25, 26]
    assert days(start=date(2026, 12, 27)) == [27] and days(end=date(2026, 12, 24)) == [24]


def test_date_range_means_exchange_days(tmp_path):
    """Three evenings in New York; in UTC each of them is already the next day."""
    for day in (22, 23, 24):
        write(tmp_path, captured_at=datetime(2026, 12, day, 20, 30, tzinfo=NEW_YORK))
    one = {"start": date(2026, 12, 23), "end": date(2026, 12, 23)}
    chains, daily = (storage.read_chains, lambda *a, **k: storage.read_daily(*a, time(16), **k))
    for got in (chains("SPX", root=tmp_path, **one), daily("SPX", root=tmp_path, **one)):
        assert len(got) == 4 and (got["session_date"] == pd.Timestamp("2026-12-23")).all()
        assert (got["captured_at"] == pd.Timestamp("2026-12-24 01:30", tz="UTC")).all()


def test_rows_come_in_a_fixed_order(tmp_path):
    one = chain().iloc[[0]]
    expiries = (date(2027, 1, 15), date(2027, 2, 15))
    terms = list(product(expiries, (5900.0, 5905.0), "CP", ("SPX", "SPXW")))
    names = ["expiry", "strike", "right", "trading_class"]
    rows = pd.concat([one.assign(**dict(zip(names, t, strict=True))) for t in terms])
    write(tmp_path, rows.sample(frac=1, random_state=3), contracts_requested=16)
    got = storage.read_chains("SPX", root=tmp_path)
    assert list(zip(got["expiry"].dt.date, got["strike"], got["right"], got["trading_class"], strict=True)) == terms


def test_only_the_wanted_quote_types(tmp_path):
    write(tmp_path)
    for wanted in (["live"], ["delayed", "frozen"], storage.QUOTE_TYPES):
        assert set(storage.read_chains("SPX", root=tmp_path, quote_types=wanted)["quote_type"]) == set(wanted)
    for wrong in ("live", [], ["real"]):
        with pytest.raises(ValueError, match="quote_types"):
            storage.read_chains("SPX", root=tmp_path, quote_types=wrong)


def test_daily_choice_can_ignore_delayed_chains(tmp_path):
    """The delayed chain is closer to 15:45, but its prices are from about 15:30."""
    write(tmp_path, chain(quote_type="delayed"))
    write(tmp_path, chain(quote_type="live"), captured_at=WHEN + timedelta(minutes=1))
    both = storage.read_daily("SPX", time(15, 45), root=tmp_path)
    assert (both["minutes_from_target"] == 0).all() and (both["quote_delay"] == "15-20 min").all()
    live = storage.read_daily("SPX", time(15, 45), root=tmp_path, quote_types=["live"])
    assert len(live) == 4 and (live["minutes_from_target"] == 1).all() and (live["quote_type"] == "live").all()


@pytest.mark.parametrize("bad", [0, 2, 4])
def test_every_good_file_survives_a_damaged_one(tmp_path, bad):
    paths = [write(tmp_path, captured_at=WHEN + timedelta(days=d)) for d in range(5)]
    whole = storage.read_chains("SPX", root=tmp_path)
    lost = whole["captured_at"].unique()[bad]
    paths[bad].write_bytes(b"")
    with pytest.warns(UserWarning, match="skipped"):
        got = storage.read_chains("SPX", root=tmp_path, skip_damaged=True)
    pd.testing.assert_frame_equal(got, whole[whole["captured_at"] != lost].reset_index(drop=True))


@pytest.mark.parametrize("damage", ["half", "middle", "empty"])
def test_damaged_file_is_named(tmp_path, damage):
    write(tmp_path)
    bad = write(tmp_path, captured_at=WHEN + timedelta(days=1))
    content = bad.read_bytes()
    middle = content[:4] + b"\xff" * (len(content) // 2) + content[4 + len(content) // 2 :]
    bad.write_bytes({"half": content[: len(content) // 2], "middle": middle, "empty": b""}[damage])
    for read in (storage.read_chains, lambda *a, **k: storage.read_daily("SPX", time(12), **k)):
        with pytest.raises(OSError, match="damaged files.*20261225T204500Z_ibkr"):
            read("SPX", root=tmp_path)
        with pytest.warns(UserWarning, match="skipped.*20261225T204500Z_ibkr"):
            got = read("SPX", root=tmp_path, skip_damaged=True)
        assert len(got) == 4 and (got["session_date"] == pd.Timestamp("2026-12-24")).all()
        with pytest.warns(UserWarning):  # the selection still counts
            assert read("SPX", root=tmp_path, skip_damaged=True, start=date(2026, 12, 25)).empty
        with pytest.warns(UserWarning):
            assert set(read("SPX", root=tmp_path, skip_damaged=True, quote_types=["live"])["quote_type"]) == {"live"}
    files(tmp_path)[0].write_bytes(b"")
    with pytest.raises(OSError, match="20261224.*20261225"):  # nothing left to read
        storage.read_chains("SPX", root=tmp_path, skip_damaged=True)


def test_unknown_underlying_is_an_error(tmp_path):
    """An empty table would hide a misspelled symbol or a wrong folder."""
    write(tmp_path)
    with pytest.raises(FileNotFoundError, match="SPY"):
        storage.read_chains("SPY", root=tmp_path)


def at_new_york(day, hour, minute=0):
    return datetime(2026, day.month, day.day, hour, minute, tzinfo=NEW_YORK)


def test_one_chain_per_day_closest_to_a_time(tmp_path):
    """Winter and summer days, so that a fixed UTC time would choose wrongly."""
    winter, summer = date(2026, 1, 15), date(2026, 7, 15)
    for day in (winter, summer):
        for hour, minute in ((10, 0), (15, 0), (15, 50), (20, 30)):
            write(tmp_path, captured_at=at_new_york(day, hour, minute))

    def chosen(at):
        got = storage.read_daily("SPX", at, root=tmp_path)
        assert (got.groupby("session_date").size() == 4).all()
        local = got["captured_at"].dt.tz_convert("America/New_York").dt.strftime("%m-%d %H:%M")
        return dict(zip(local, got["minutes_from_target"], strict=True))

    assert chosen(time(15, 45)) == {"01-15 15:50": 5, "07-15 15:50": 5}
    assert chosen(time(14, 0)) == {"01-15 15:00": 60, "07-15 15:00": 60}
    assert chosen(time(23, 59)) == {"01-15 20:30": -209, "07-15 20:30": -209}  # already tomorrow in UTC
    assert chosen(time(0, 0)) == {"01-15 10:00": 600, "07-15 10:00": 600}


def test_equally_close_chains_give_the_earlier_one(tmp_path):
    """Taking the later one would use information from after the target time."""
    day = date(2026, 1, 15)
    write(tmp_path, captured_at=at_new_york(day, 16))
    write(tmp_path, captured_at=at_new_york(day, 14))
    got = storage.read_daily("SPX", time(15, 0), root=tmp_path)
    assert (got["minutes_from_target"] == -60).all() and len(got) == 4


def test_two_sources_at_the_same_moment_are_not_mixed(tmp_path):
    write(tmp_path, source="b")
    write(tmp_path, source="a")
    got = storage.read_daily("SPX", time(15, 45), root=tmp_path)
    assert len(got) == 4 and (got["source"] == "a").all()


def test_daily_selection_respects_dates_and_keeps_types(tmp_path):
    for day in range(3):
        write(tmp_path, captured_at=WHEN + timedelta(days=day))
    got = storage.read_daily("SPX", time(12), start=date(2026, 12, 25), end=date(2026, 12, 25), root=tmp_path)
    assert got["session_date"].unique().tolist() == [pd.Timestamp("2026-12-25")]
    empty = storage.read_daily("SPX", time(12), start=date(2030, 1, 1), root=tmp_path)
    assert empty.empty and empty.dtypes.equals(got.dtypes)
    with pytest.raises(ValueError, match="without a time zone"):
        storage.read_daily("SPX", time(12, tzinfo=timezone.utc), root=tmp_path)
