"""Recording chains from Interactive Brokers, against a scripted client: no network, no account."""

import ast
import re
import subprocess
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ib_async import IB, Contract, ContractDetails, Event, OptionChain, OptionComputation, RequestError, Ticker

from quantdesk import cli, ibkr, options, storage

SOURCE = Path(ibkr.__file__).parent
NOON = datetime(2026, 12, 21, 17, 0, tzinfo=timezone.utc)  # Monday, 12:00 in New York
HOURS = "20261221:0930-20261221:1600;20261222:0930-20261222:1600"
EXPIRIES = ["20261223", "20261230", "20270115", "20270219"]  # in 2, 9, 25 and 60 days
SPY = ibkr.Underlying("SPY")


class FakeIB:
    """Answers like TWS, on a clock that only moves in ``sleep``.

    The underlying costs 100 plus one cent per second. An option gets its quote after ``delay`` seconds.
    """

    def __init__(self, strikes=(90.0, 95.0, 100.0, 105.0, 110.0), listed=None, delay=0.3):
        self.now = self.start = NOON
        self.strikes = list(strikes)
        self.listed = set(strikes if listed is None else listed)
        self.delay = delay
        self.errorEvent = Event("errorEvent")
        self.up = True
        self.stock_type, self.option_type = 1, 3
        self.fails = {}  # expiry -> exception for its contract lookup
        self.changes = {}  # (strike, right) -> values that replace those of the default quote
        self.at = []  # (time, action), for events in the middle of a download
        self.open, self.quoted, self.most_open, self.calls = {}, [], 0, []
        self.stock = ContractDetails(
            contract=Contract(secType="STK", symbol="SPY", conId=1, exchange="SMART", currency="USD"),
            timeZoneId="US/Eastern", liquidHours=HOURS,
        )  # fmt: skip
        self.chains = [self.chain("SPY"), self.chain("2SPY"), self.chain("SPY", exchange="CBOE")]

    def chain(self, trading_class, expiries=EXPIRIES, exchange="SMART"):
        return OptionChain(exchange, 1, trading_class, "100", list(expiries), list(self.strikes))

    def isConnected(self):
        return self.up

    def disconnect(self):
        self.up = False

    def reqMarketDataType(self, kind):
        self.asked_type = kind

    def reqSecDefOptParams(self, symbol, exchange, sec_type, con_id):
        assert (symbol, exchange, con_id) == (self.stock.contract.symbol, "", 1)
        return self.chains

    def reqContractDetails(self, contract):
        if contract.secType != "OPT":
            return [self.stock]
        expiry = contract.lastTradeDateOrContractMonth
        self.calls.append((expiry, contract.tradingClass))
        if expiry in self.fails:
            raise self.fails[expiry]
        found = []
        for i, strike in enumerate(sorted(self.listed)):
            for j, right in enumerate("CP"):
                con_id = int(expiry) * 1000 + i * 2 + j + 500 * (contract.tradingClass != "SPY")
                option = Contract(
                    secType="OPT", symbol=contract.symbol, conId=con_id, lastTradeDateOrContractMonth=expiry,
                    strike=strike, right=right, multiplier="100", exchange=contract.exchange, currency="USD",
                    tradingClass=contract.tradingClass,
                )  # fmt: skip
                found.append(ContractDetails(contract=option, realExpirationDate=expiry))
        return found

    def reqMktData(self, contract, ticks=""):
        if not self.up:
            raise ConnectionError("Not connected")
        ticker = Ticker(contract=contract)
        self.open[contract.conId] = (ticker, self.now, contract)
        self.most_open = max(self.most_open, len(self.open))
        if contract.secType == "OPT":
            assert ticks == "101"  # without it no open interest comes
            self.quoted.append(contract)
        return ticker

    def cancelMktData(self, contract):
        del self.open[contract.conId]

    def spot(self):
        return round(100 + (self.now - self.start).total_seconds() / 100, 4)

    def sleep(self, seconds):
        self.now += timedelta(seconds=seconds)
        while self.at and self.at[0][0] <= self.now:
            self.at.pop(0)[1]()
        if not self.up:
            return
        for ticker, asked, contract in self.open.values():
            if contract.secType != "OPT":
                values = {"marketDataType": self.stock_type, "last": self.spot(), "bid": -1.0, "ask": -1.0}
            elif (self.now - asked).total_seconds() >= self.delay and np.isnan(ticker_value(ticker.bid)):
                values = self.quote(contract)
            else:
                continue
            for name, value in {**values, "time": self.now}.items():
                setattr(ticker, name, value)

    def quote(self, contract):
        interest = "callOpenInterest" if contract.right == "C" else "putOpenInterest"
        other = "putOpenInterest" if contract.right == "C" else "callOpenInterest"
        values = {
            "marketDataType": self.option_type, "bid": 1.0, "ask": 1.1, "bidSize": 5.0, "askSize": 6.0,
            "volume": 7.0, interest: 80.0, other: 0.0,
            "modelGreeks": OptionComputation(
                0, impliedVol=0.2, delta=0.5 if contract.right == "C" else -0.5, gamma=0.01, vega=0.1, theta=-0.05
            ),
        }  # fmt: skip
        return {**values, **self.changes.get((contract.strike, contract.right), {})}


def ticker_value(value):
    return np.nan if value is None else value


def make(fake, **settings):
    return ibkr.Desk(ibkr.ReadOnly(fake), clock=lambda: fake.now, **settings)


def run(fake, root=None, days=(9, 25), underlyings=(SPY,), lines=80, **settings):
    said = []
    code = ibkr.run(make(fake, lines=lines), underlyings, days=days, root=root, say=said.append, **settings)
    return code, "\n".join(said)


# --- no orders, ever


def order_functions():
    """Everything in ib_async that touches orders, executions or the exercise of options."""
    words = ("order", "trade", "exercise", "fill", "execution", "oneCancels")
    names = {n for n in dir(IB) if not n.startswith("_") and any(w.lower() in n.lower() for w in words)}
    assert {"placeOrder", "cancelOrder", "whatIfOrder", "exerciseOptions"} <= names
    return names | {"reqGlobalCancel"}


def test_package_names_no_order_function():
    """Looks at names and texts of the whole package, so getattr(ib, "placeOrder") is found too."""
    forbidden = {n.lower() for n in order_functions()}
    for file in SOURCE.rglob("*.py"):
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            found = {getattr(node, key, None) for key in ("attr", "id", "name", "value", "module")}
            used = {x.lower() for x in found if isinstance(x, str)}
            allowed = {"trades"} if file.name != "ibkr.py" else set()  # other modules count trades in a backtest
            assert not used & (forbidden - allowed), (file.name, node.lineno)


def test_only_allowed_functions_are_called():
    tree = ast.parse((SOURCE / "ibkr.py").read_text(encoding="utf-8"))
    used, raw = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            owner = ast.unparse(node.value)
            if owner in ("self.ib", "desk.ib"):
                used.add(node.attr)
            elif owner == "ib":
                raw.add(node.attr)
            assert owner != "self._ib" and node.attr != "_ib" or owner == "self"
    assert used <= ibkr.ALLOWED and used
    assert raw == {"client", "RequestTimeout", "RaiseRequestErrors", "connect", "errorEvent", "reqMarketDataType"}
    assert not ibkr.ALLOWED & order_functions()
    assert all(hasattr(IB(), name) for name in ibkr.ALLOWED)
    for file in SOURCE.rglob("*.py"):  # nobody else talks to Interactive Brokers
        assert file.name == "ibkr.py" or not re.search(r"(import|from) ib_async", file.read_text(encoding="utf-8"))


def test_every_other_function_is_refused():
    ib = ibkr.ReadOnly(IB())
    others = {n for n in dir(IB) if not n.startswith("_")} - ibkr.ALLOWED
    assert len(others) > 50
    for name in others:
        with pytest.raises(PermissionError, match=name):
            getattr(ib, name)
    assert ib.isConnected() is False


def test_connection_is_read_only_and_asks_for_no_account_data(monkeypatch):
    seen = {}
    monkeypatch.setattr(IB, "connect", lambda self, *a, **k: seen.update(k, address=a, rate=self.client.MaxRequests))
    assert isinstance(ibkr.connect(port=7496, rate=33), ibkr.ReadOnly)
    assert seen["readonly"] is True and not seen["fetchFields"]
    assert seen["address"] == ("127.0.0.1", 7496) and seen["rate"] == 33


# --- the plan


def test_nearest_expiries():
    today = date(2026, 12, 21)
    listed = {today + timedelta(days=d) for d in (-3, 2, 9, 11, 30, 60)}

    def chosen(*days):
        return [(e - today).days for e in ibkr.nearest_expiries(listed, today, days)]

    assert chosen(7, 14, 30, 45, 60, 90) == [9, 11, 30, 60]  # 45 is as close to 30 as to 60: the earlier one
    assert chosen(10) == [9] and chosen(0) == [2] and chosen(1000) == [60]
    assert ibkr.nearest_expiries({today - timedelta(days=1)}, today, [7]) == []


def test_plan_takes_only_near_expiries_strikes_in_range_and_own_class():
    fake = FakeIB(strikes=(89.0, 90.0, 100.0, 110.0, 111.0))
    plan = make(fake).plan(SPY, days=(7, 30))
    assert plan.expiries == [date(2026, 12, 30), date(2027, 1, 15)]
    assert fake.calls == [("20261230", "SPY"), ("20270115", "SPY")]  # not 2SPY
    assert {d.contract.strike for d in plan.contracts} == {100.0, 110.0} | ({90.0} if plan.price <= 100 else set())
    assert plan.requested == len(plan.contracts) and plan.unlisted == 0 and not fake.quoted


def test_days_are_counted_from_the_date_at_the_exchange():
    """20:00 in New York on the 21st is already the 22nd in UTC. 5 days on, the 23rd is closer than the 30th."""
    fake = FakeIB()
    fake.now = fake.start = datetime(2026, 12, 22, 1, 0, tzinfo=timezone.utc)
    assert make(fake).plan(SPY, days=(5,)).expiries == [date(2026, 12, 23)]


@pytest.mark.parametrize(
    "last, bid, ask, expected",
    [(100.0, 98.0, 99.0, 100.0), (-1.0, 98.0, 99.0, 98.5), (np.nan, 98.0, np.nan, 97.0), (0.0, -1.0, 99.0, 97.0)],
)
def test_price_that_strikes_are_measured_from(last, bid, ask, expected):
    """The last price, else the middle of bid and ask, else yesterday's close."""
    fake = FakeIB()
    fake.sleep = lambda seconds: setattr(fake, "now", fake.now + timedelta(seconds=seconds))
    real = fake.reqMktData

    def stream(contract, ticks=""):
        ticker = real(contract, ticks)
        ticker.last, ticker.bid, ticker.ask, ticker.close = last, bid, ask, 97.0
        return ticker

    fake.reqMktData = stream
    assert make(fake).plan(SPY).price == expected


def test_index_uses_all_its_classes():
    fake = FakeIB(strikes=(100.0,))
    fake.stock.contract.symbol = "SPX"
    fake.chains = [fake.chain("SPX", ["20270115"], "CBOE"), fake.chain("SPXW", EXPIRIES, "CBOE")]
    plan = make(fake).plan(ibkr.Underlying("SPX", "IND", "CBOE"), days=(9, 25))
    assert [(d.contract.lastTradeDateOrContractMonth, d.contract.tradingClass) for d in plan.contracts[::2]] == [
        ("20261230", "SPXW"), ("20270115", "SPX"), ("20270115", "SPXW")
    ]  # fmt: skip


def test_contracts_that_do_not_exist_are_counted_apart(tmp_path):
    fake = FakeIB(listed=(95.0, 100.0, 105.0))
    code, said = run(fake, tmp_path)
    got = storage.read_chains("SPY", root=tmp_path)
    # 90 is out of range by the time the price is known, 110 is planned but not listed
    assert (got["contracts_requested"] == 16).all() and (got["contracts_unlisted"] == 4).all()
    assert (got["contracts_received"] == 12).all() and len(got) == 12
    assert code == 0 and "12 of 12 contracts" in said


def test_no_such_contract_answer_means_not_listed(tmp_path):
    fake = FakeIB()
    fake.fails["20270115"] = RequestError(5, 200, "No security definition")
    assert run(fake, tmp_path)[0] == 0
    got = storage.read_chains("SPY", root=tmp_path)
    assert (got["contracts_unlisted"] == 8).all() and (got["contracts_requested"] == 16).all() and len(got) == 8


@pytest.mark.parametrize("error", [TimeoutError(), RequestError(5, 100, "Max rate"), ConnectionError("lost")])
def test_missing_answer_makes_the_chain_incomplete(tmp_path, error):
    """The open point of the design: without an answer nobody knows whether the contracts exist."""
    fake = FakeIB()
    fake.fails["20270115"] = error
    code, said = run(fake, tmp_path)
    got = storage.read_chains("SPY", root=tmp_path)
    assert (got["contracts_requested"] == 16).all() and (got["contracts_unlisted"] == 0).all() and len(got) == 8
    assert code == 1 and "no answer about 8 contracts" in said and "incomplete: 8" in said


def test_connection_lost_during_the_plan_does_not_look_complete(tmp_path):
    fake = FakeIB()

    def lose(contract, real=fake.reqContractDetails):
        if contract.lastTradeDateOrContractMonth == "20270115":
            fake.up = False
            raise ConnectionError("Socket disconnect")
        return real(contract)

    fake.reqContractDetails = lose
    code, said = run(fake, tmp_path)
    assert code == 1 and "0 of 16 contracts" in said and "nothing stored for SPY" in said
    assert not list(tmp_path.rglob("*.parquet"))


def test_too_many_contracts_stop_everything_before_the_start(tmp_path):
    fake = FakeIB(strikes=np.arange(90.0, 111.0))
    code, said = run(fake, tmp_path, max_contracts=20)
    count = int(re.search(r"ERROR SPY: (\d+) contracts are more than the limit of 20", said)[1])
    assert code == 2 and count == 80 and "Nothing was downloaded" in said
    assert not fake.quoted and not list(tmp_path.rglob("*.parquet"))
    low, high = map(float, re.search(r"--strikes (\S+) (\S+) would fit", said).groups())
    code, said = run(FakeIB(strikes=np.arange(90.0, 111.0)), tmp_path, max_contracts=20, strikes=(low, high))
    assert code == 0 and ("20 of 20" in said or "18 of 18" in said)


def test_limit_itself_is_allowed(tmp_path):
    assert run(FakeIB(), tmp_path, max_contracts=16)[0] == 0
    assert run(FakeIB(), tmp_path / "b", max_contracts=15)[0] == 2


def test_dry_run_requests_no_option_price(tmp_path):
    fake = FakeIB()
    code, said = run(fake, tmp_path, dry_run=True)
    assert code == 0 and not fake.quoted and not list(tmp_path.rglob("*"))
    assert "2026-12-30 (9d), 2027-01-15 (25d)" in said and "16 contracts to download" in said
    assert "at most about 0 min 40 s" in run(FakeIB(), dry_run=True, lines=5)[1]  # 16 contracts, 4 at a time, 10 s


# --- the download


def test_each_row_has_the_underlying_of_its_own_moment(tmp_path):
    """One line for options, so the contracts come one after another while the stock rises a cent a second."""
    fake = FakeIB(delay=2.0)
    assert run(fake, tmp_path, lines=2)[0] == 0
    got = storage.read_chains("SPY", root=tmp_path)
    assert got["quote_time"].nunique() == 16  # really at different moments
    seconds = (got["quote_time"] - pd.Timestamp(NOON)).dt.total_seconds()
    np.testing.assert_allclose(got["underlying_last"], 100 + seconds / 100, atol=1e-3)
    assert (got["underlying_quote_time"] == got["quote_time"]).all()
    assert got["underlying_last"].max() - got["underlying_last"].min() > 0.25


def test_underlying_is_that_of_the_price_not_of_the_end(tmp_path):
    """The price comes after 0.3 s, but the contract stays open for 10 s because its IV never arrives."""
    fake = FakeIB()
    fake.changes = {(k, r): {"modelGreeks": None} for k in fake.strikes for r in "CP"}
    run(fake, tmp_path)
    got = storage.read_chains("SPY", root=tmp_path)
    seconds = (got["quote_time"] - pd.Timestamp(NOON)).dt.total_seconds()
    assert len(got) == 16 and seconds.max() < 1
    np.testing.assert_allclose(got["underlying_last"], 100 + seconds / 100, atol=1e-3)


def test_values_of_a_row(tmp_path):
    fake = FakeIB()
    fake.changes[(100.0, "P")] = {"bid": -1.0, "bidSize": 0.0, "volume": np.nan, "ask": 0.05}
    fake.changes[(105.0, "P")] = {"modelGreeks": OptionComputation(0, None, None, None, None, None, None, None, None)}
    fake.changes[(105.0, "C")] = {"callOpenInterest": 0.0, "modelGreeks": OptionComputation(0, impliedVol=1.7e308)}
    run(fake, tmp_path)
    got = storage.read_chains("SPY", root=tmp_path).set_index(["expiry", "strike", "right"]).sort_index()
    row = got.loc[(pd.Timestamp("2026-12-30"), 95.0, "C")]
    expected = {
        "bid": 1.0, "ask": 1.1, "bid_size": 5, "ask_size": 6, "volume": 7, "open_interest": 80, "iv": 0.2,
        "delta": 0.5, "gamma": 0.01, "theta": -0.05, "vega": 0.1, "iv_basis": "model", "multiplier": 100,
        "currency": "USD", "trading_class": "SPY", "quote_time_basis": "received", "quote_issues": "",
        "greek_units": "unverified", "exchange_tz": "US/Eastern", "source": "ibkr",
        "last_trade_date": pd.Timestamp("2026-12-30"), "session_date": pd.Timestamp("2026-12-21"),
    }  # fmt: skip
    assert {name: row[name] for name in expected} == expected
    assert pd.isna(row["underlying_bid"]) and pd.isna(row["underlying_ask"])  # -1 is "no quote", not a price
    empty = got.loc[(pd.Timestamp("2026-12-30"), 100.0, "P")]
    assert pd.isna(empty["bid"]) and pd.isna(empty["volume"]) and empty["ask"] == 0.05 and empty["bid_size"] == 0
    assert empty["open_interest"] == 80  # that of the put, not of the call
    for right in "CP":
        assert got.loc[(slice(None), 105.0, right), ["iv", "delta", "theta", "iv_basis"]].isna().all().all()
    assert (got.loc[(slice(None), 105.0, "C"), "open_interest"] == 0).all()


def test_expiry_and_last_trading_day_can_differ(tmp_path):
    """Options settled in the morning stop trading the day before."""
    fake = FakeIB(strikes=(100.0,))
    real = fake.reqContractDetails

    def details(contract):
        found = real(contract)
        for d in found if contract.secType == "OPT" else []:
            d.realExpirationDate = "20261231"
        return found

    fake.reqContractDetails = details
    run(fake, tmp_path, days=(9,))
    got = storage.read_chains("SPY", root=tmp_path)
    assert (got["expiry"] == pd.Timestamp("2026-12-31")).all()
    assert (got["last_trade_date"] == pd.Timestamp("2026-12-30")).all()


@pytest.mark.parametrize("number, name", [(1, "live"), (2, "frozen"), (3, "delayed"), (4, "delayed_frozen")])
def test_quote_type_is_the_reported_one(tmp_path, number, name):
    fake = FakeIB()
    fake.option_type = number
    run(fake, tmp_path)
    got = storage.read_chains("SPY", root=tmp_path)
    assert fake.asked_type == 3  # delayed where there is no subscription
    assert (got["quote_type"] == name).all() and (got["underlying_quote_type"] == "live").all()
    assert (got["quote_delay"] == storage.QUOTE_DELAYS[name]).all()


@pytest.mark.parametrize("unknown", [None, 5])
def test_quotes_of_unknown_type_are_not_stored(tmp_path, unknown):
    fake = FakeIB()
    fake.changes[(100.0, "P")] = {"marketDataType": unknown}
    code, said = run(fake, tmp_path)
    got = storage.read_chains("SPY", root=tmp_path)
    assert len(got) == 14 and (got["contracts_requested"] == 16).all() and (got["contracts_unlisted"] == 0).all()
    assert code == 1 and "incomplete: 2 quote type unknown" in said


def test_unknown_type_of_the_underlying_stores_nothing(tmp_path):
    fake = FakeIB()
    fake.stock_type = None
    code, said = run(fake, tmp_path)
    assert code == 1 and "16 quote type of the underlying unknown" in said and "nothing stored" in said
    assert not fake.quoted and not list(tmp_path.rglob("*.parquet"))


def test_silent_contract_is_missing(tmp_path):
    fake = FakeIB()
    fake.changes[(105.0, "C")] = {"bid": np.nan, "ask": np.nan}
    code, said = run(fake, tmp_path)
    assert len(storage.read_chains("SPY", root=tmp_path)) == 14 and code == 1 and "2 no quote arrived" in said


def lose_socket(fake):
    fake.up = False


def lose_server(fake):
    fake.errorEvent.emit(-1, 1100, "Connectivity between IB and TWS has been lost", None)


@pytest.mark.parametrize("lose", [lose_socket, lose_server])
def test_lost_connection_leaves_a_visibly_incomplete_chain(tmp_path, lose):
    fake = FakeIB(delay=2.0)
    fake.at = [(NOON + timedelta(seconds=9), lambda: lose(fake))]
    code, said = run(fake, tmp_path, lines=3, underlyings=(SPY,))
    got = storage.read_chains("SPY", root=tmp_path)
    assert 0 < len(got) < 16 and (got["contracts_received"] == len(got)).all()
    assert (got["contracts_requested"] == 16).all() and (got["contracts_unlisted"] == 0).all()
    assert code == 1 and f"incomplete: {16 - len(got)} connection lost or no answer" in said
    assert got["bid"].notna().all()


def test_quotes_still_waiting_at_a_lost_connection_are_missing(tmp_path):
    """Bid and ask are there, implied volatility is not: such a chain must not look complete."""
    fake = FakeIB()
    fake.changes = {(105.0, right): {"modelGreeks": None} for right in "CP"}
    fake.at = [(NOON + timedelta(seconds=5), lambda: lose_socket(fake))]
    code, said = run(fake, tmp_path)
    got = storage.read_chains("SPY", root=tmp_path)
    assert code == 1 and "incomplete: 4 connection lost" in said and len(got) == 12 and got["iv"].notna().all()


def test_harmless_messages_do_not_stop_the_download(tmp_path):
    fake = FakeIB(delay=2.0)
    fake.at = [(NOON + timedelta(seconds=1), lambda: fake.errorEvent.emit(-1, 2104, "data farm OK", None))]
    assert run(fake, tmp_path)[0] == 0


def test_lines_are_never_exceeded_and_all_are_released(tmp_path):
    fake = FakeIB()
    run(fake, tmp_path, lines=5)
    assert fake.most_open == 5 and len(fake.quoted) == 16
    assert [c.secType for _, _, c in fake.open.values()] == ["STK"]  # the underlying stays open to the end


def test_five_full_underlyings_fit_in_fifteen_minutes(tmp_path):
    """The slowest case: no contract ever delivers everything, so each one takes the full waiting time."""
    fake = FakeIB(strikes=np.linspace(95, 105, 150))
    fake.changes = {(k, r): {"modelGreeks": None} for k in fake.strikes for r in "CP"}
    desk = make(fake)
    plans = [desk.plan(SPY, days=(9, 25)) for _ in range(5)]
    assert [p.to_download for p in plans] == [600] * 5
    seconds = sum(desk.capture(p, tmp_path).seconds for p in plans)
    assert seconds < 15 * 60
    assert seconds == pytest.approx(3000 * ibkr.WAIT / 75, rel=0.1)  # the estimate shown before the start


def test_one_failing_underlying_does_not_cost_the_others(tmp_path):
    fake = FakeIB()
    real = fake.reqContractDetails
    fake.reqContractDetails = lambda c: [] if c.symbol == "TYPO" else real(c)
    code, said = run(fake, tmp_path, underlyings=(ibkr.Underlying("TYPO"), SPY))
    assert code == 1 and "ERROR TYPO" in said and len(storage.read_chains("SPY", root=tmp_path)) == 16


def test_a_chain_that_cannot_be_stored_does_not_cost_the_others(tmp_path, monkeypatch):
    real, full = storage.write_chain, []

    def disk(*args, **kwargs):
        if not full:
            full.append(True)
            raise OSError("disk full")
        return real(*args, **kwargs)

    monkeypatch.setattr(storage, "write_chain", disk)
    code, said = run(FakeIB(), tmp_path, underlyings=(SPY, SPY))
    assert code == 1 and "nothing stored: disk full" in said and len(storage.read_chains("SPY", root=tmp_path)) == 16


def test_no_price_of_the_underlying_is_an_error(tmp_path):
    fake = FakeIB()
    fake.sleep = lambda seconds: setattr(fake, "now", fake.now + timedelta(seconds=seconds))
    code, said = run(fake, tmp_path)
    assert code == 1 and "no price arrived" in said


# --- closed exchange, second capture, units


@pytest.mark.parametrize(
    "now, hours, warned",
    [
        (NOON, HOURS, None),
        (NOON.replace(hour=21), HOURS, "is closed"),  # 16:00 in New York, the closing time itself
        (NOON.replace(hour=14, minute=29), HOURS, "is closed"),
        (NOON.replace(hour=14, minute=30), HOURS, None),
        (NOON, "20261221:CLOSED", "is closed"),
        (NOON, "", "trading hours unknown"),
    ],
)
def test_closed_exchange_gives_a_warning(tmp_path, now, hours, warned):
    fake = FakeIB()
    fake.now = fake.start = now
    fake.stock.liquidHours = hours
    code, said = run(fake, tmp_path)
    assert code == 0 and ("the exchange" in said) == (warned is not None) and (warned or "") in said


def test_only_one_capture_at_a_time(tmp_path):
    lock = tmp_path / "lock"
    code = (
        "import sys; from pathlib import Path; from quantdesk import ibkr\n"
        "with ibkr.single_capture(Path(sys.argv[1])): print('free')"
    )

    def other():
        return subprocess.run([sys.executable, "-c", code, str(lock)], capture_output=True, text=True, timeout=60)

    with ibkr.single_capture(lock):
        blocked = other()
        assert blocked.returncode != 0 and "another capture is still running" in blocked.stderr
        with pytest.raises(RuntimeError, match="another capture"):
            with ibkr.single_capture(lock):
                pass
    assert other().stdout.strip() == "free"


def test_a_crashed_capture_leaves_no_lock(tmp_path):
    lock = tmp_path / "lock"
    code = (
        "import os, sys; from pathlib import Path; from quantdesk import ibkr\n"
        "with ibkr.single_capture(Path(sys.argv[1])): os._exit(9)"
    )
    assert subprocess.run([sys.executable, "-c", code, str(lock)], timeout=60).returncode == 9
    with ibkr.single_capture(lock):
        pass


@pytest.mark.parametrize("theta, vega", [(1, 1), (365 / 252, 1), (365, 100)])
def test_unit_check_finds_the_units(theta, vega):
    """A source with another interest rate and a dividend, in three kinds of units."""
    day, rows = date(2026, 12, 21), []
    for days in (2, 3, 4, 5, 30, 60):
        for strike in np.arange(90, 111, 1.0 if days > 14 else 0.1):
            for right, kind in (("C", "call"), ("P", "put")):
                g = options.greeks(100, strike, days / 365, 0.02, 0.2, kind)
                rows.append(
                    {"expiry": day + timedelta(days=days), "strike": strike, "right": right, "iv": 0.2, **g,
                     "underlying_last": 100.0, "underlying_bid": None, "underlying_ask": None}
                )  # fmt: skip
    q = pd.DataFrame(rows)
    q[["theta", "vega"]] *= [theta, vega]
    # in the last days hours matter, so the theta of such options says nothing about units
    q.loc[q["expiry"] < day + timedelta(days=14), "theta"] *= 5
    got = ibkr.unit_check(q, day)
    assert got["theta"] == pytest.approx(theta, rel=0.05) and got["vega"] == pytest.approx(vega, rel=0.05)
    assert ibkr.unit_check(q[q["right"] == "C"], day) is None
    q["underlying_last"], q["underlying_bid"], q["underlying_ask"] = None, 99.9, 100.1
    assert ibkr.unit_check(q, day)["vega"] == pytest.approx(vega, rel=0.05)


# --- the command


def test_underlying_names():
    assert ibkr.Underlying.parse("spy") == SPY
    assert ibkr.Underlying.parse("SPX:IND:CBOE") == ibkr.Underlying("SPX", "IND", "CBOE", "USD")
    assert ibkr.Underlying.parse("SAP:STK:SMART:EUR").currency == "EUR"
    for wrong in ("", "SPX:IND", "SPX:FUT:CME", "A:STK:B:C:D", "SPX::CBOE"):
        with pytest.raises(ValueError):
            ibkr.Underlying.parse(wrong)


def test_command_line(tmp_path, monkeypatch, capsys):
    fake, seen = FakeIB(), {}
    monkeypatch.setattr(ibkr, "connect", lambda *a: seen.update(connect=a) or ibkr.ReadOnly(fake))
    monkeypatch.setattr(ibkr.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(ibkr, "run", lambda desk, underlyings, **k: seen.update(k, u=underlyings, desk=desk) or 1)
    monkeypatch.setenv(storage.ENV_VAR, str(tmp_path / "data"))
    assert cli.main(["capture", "SPY", "SPX:IND:CBOE"]) == 1
    assert seen["connect"] == ("127.0.0.1", 7497, 71, 40) and seen["desk"].lines == 80
    assert seen["days"] == [7, 14, 30, 45, 60, 90] and seen["max_contracts"] == 600 and seen["dry_run"] is False
    assert [u.symbol for u in seen["u"]] == ["SPY", "SPX"] and seen["root"] == tmp_path / "data"
    assert not fake.up  # disconnected
    cli.main(["capture", "SPY", "--days", "5", "--strikes", "0.95", "1.05", "--max-contracts", "9", "--dry-run"])
    assert (seen["days"], seen["strikes"], seen["max_contracts"], seen["dry_run"]) == ([5], (0.95, 1.05), 9, True)
    for wrong in (["--strikes", "1.1", "0.9"], ["--days", "-1"], ["--lines", "1"], ["--lines", "2", "QQQ"], ["SPY"]):
        with pytest.raises(SystemExit):
            cli.main(["capture", "SPY", *wrong] if wrong[-1] != "QQQ" else ["capture", "SPY", "QQQ", "--lines", "2"])
    monkeypatch.delenv(storage.ENV_VAR)
    with pytest.raises(SystemExit):
        cli.main(["capture", "SPY"])
    assert "no data folder" in capsys.readouterr().err


def test_no_connection_gives_a_readable_error(tmp_path, monkeypatch, capsys):
    def refuse(*args):
        raise ConnectionRefusedError("refused")

    monkeypatch.setattr(ibkr, "connect", refuse)
    monkeypatch.setattr(ibkr.tempfile, "gettempdir", lambda: str(tmp_path))
    assert cli.main(["capture", "SPY", "--dry-run"]) == 1
    assert "Is TWS running" in capsys.readouterr().err
