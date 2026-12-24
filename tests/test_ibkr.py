"""Recording chains from Interactive Brokers, against a scripted client: no network, no account."""

import ast
import os
import re
import subprocess
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ib_async import IB, Contract, ContractDetails, Event, OptionChain, OptionComputation, RequestError, Ticker
from ib_async.client import Client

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
        self.stock_every = 0.0  # seconds between two prices of the underlying; 0 means at every look
        self.stock_quote = {}  # values that replace those of the default price
        self.rights = "CP"  # how TWS spells the two rights
        self.fails = {}  # expiry -> exception for its contract lookup
        self.changes = {}  # (strike, right) -> values that replace those of the default quote
        self.at = []  # (time, action), for events in the middle of a download
        self.later = []  # (seconds after the request, values) for every option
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
        stock = self.stock.contract
        assert (contract.symbol, contract.currency) == (stock.symbol, stock.currency)
        if contract.secType != "OPT":
            assert (contract.secType, contract.exchange) == (stock.secType, stock.exchange)
            return [self.stock]
        expiry = contract.lastTradeDateOrContractMonth
        assert contract.exchange == "SMART" or contract.symbol != "SPY"
        self.calls.append((expiry, contract.tradingClass))
        if expiry in self.fails:
            raise self.fails[expiry]
        found = []
        for i, strike in enumerate(sorted(self.listed)):
            for j, right in enumerate(self.rights):
                con_id = int(expiry) * 1000 + i * 2 + j + 500 * (contract.tradingClass != "SPY")
                option = Contract(
                    secType="OPT", symbol=contract.symbol, conId=con_id, lastTradeDateOrContractMonth=expiry,
                    strike=strike, right=right, multiplier=contract.multiplier,
                    exchange=contract.exchange, currency=contract.currency,
                    tradingClass=contract.tradingClass,
                )  # fmt: skip
                found.append(ContractDetails(contract=option, realExpirationDate=expiry))
        return found

    def reqMktData(self, contract, ticks=""):
        if not self.up:
            raise ConnectionError("Not connected")
        ticker = Ticker(contract=contract)
        ticker.marketDataType = 1  # as in ib_async 2.1: "live" before TWS has said anything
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
                if ticker.time and (self.now - ticker.time).total_seconds() < self.stock_every:
                    continue
                values = {"marketDataType": self.stock_type, "last": self.spot(), "bid": -1.0, "ask": -1.0}
                values |= self.stock_quote
            else:
                values, before = {}, self.now - timedelta(seconds=seconds)
                for after, news in [(self.delay, self.quote(contract)), *self.later]:
                    if (before - asked).total_seconds() < after <= (self.now - asked).total_seconds():
                        values |= news
            if values.get("marketDataType", 0) is None:
                del values["marketDataType"]  # TWS says nothing, so the ticker keeps what it had
            for name, value in ({**values, "time": self.now} if values else {}).items():
                setattr(ticker, name, value)

    def quote(self, contract):
        call = contract.right.startswith("C")
        interest, other = ("callOpenInterest", "putOpenInterest")[:: 1 if call else -1]
        values = {
            "marketDataType": self.option_type, "bid": 1.0, "ask": 1.1, "bidSize": 5.0, "askSize": 6.0,
            "volume": 7.0, interest: 80.0, other: 0.0,
            "modelGreeks": OptionComputation(
                0, impliedVol=0.2, delta=0.5 if call else -0.5, gamma=0.01, vega=0.1, theta=-0.05,
                undPrice=99.5,
            ),
        }  # fmt: skip
        return {**values, **self.changes.get((contract.strike, contract.right[0]), {})}


class CheckedDesk(ibkr.Desk):
    """Checks for every plan and download of every test that the counts add up."""

    def plan(self, *args, **kwargs):
        plan = super().plan(*args, **kwargs)
        assert plan.requested == plan.unlisted + plan.to_download and len(plan.distances) == plan.to_download
        assert len(plan.contracts) <= plan.to_download
        return plan

    def capture(self, plan, root=None):
        result = super().capture(plan, root)
        assert result.received + sum(result.problems.values()) == plan.to_download
        assert result.complete == (not result.problems)
        return result


def make(fake, **settings):
    return CheckedDesk(ibkr.ReadOnly(fake), clock=lambda: fake.now, **settings)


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
    assert ibkr.ALLOWED == {
        "cancelMktData", "disconnect", "errorEvent", "isConnected", "reqContractDetails", "reqMarketDataType",
        "reqMktData", "reqSecDefOptParams", "sleep",
    }  # fmt: skip
    assert used <= ibkr.ALLOWED and used
    assert raw == {
        "client", "RequestTimeout", "RaiseRequestErrors", "connect", "errorEvent", "reqMarketDataType",
        "reqPositionsAsync",
    }  # fmt: skip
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
    monkeypatch.setattr(IB, "connect", lambda self, *a, **k: seen.update(k, address=a, ib=self))
    assert isinstance(ibkr.connect("tws", 7496, 5, 33), ibkr.ReadOnly)
    assert seen["readonly"] is True and not seen["fetchFields"]
    assert seen["clientId"] == 5 and 0 < seen["timeout"] <= 60  # 0 would mean waiting for ever
    assert seen["address"] == ("tws", 7496) and seen["ib"].client.MaxRequests == 33
    assert seen["ib"].RaiseRequestErrors is True  # otherwise a refused lookup would look like "no such contract"
    assert 0 < seen["ib"].RequestTimeout <= 120


class Wire:
    """TWS behind the real ``ib_async``: answers the messages of its client, so that its own code runs too."""

    def __init__(self, monkeypatch):
        self.sent, self.refusal, self.types = [], None, True
        self.now = NOON
        self.streams = {}
        wire = self

        async def connect(client, *args, **kwargs):
            pass

        monkeypatch.setattr(Client, "connectAsync", connect)
        monkeypatch.setattr(Client, "isReady", lambda client: True)
        monkeypatch.setattr(Client, "isConnected", lambda client: True)
        monkeypatch.setattr(Client, "getAccounts", lambda client: ["DU0"])
        monkeypatch.setattr(Client, "serverVersion", lambda client: 200)
        monkeypatch.setattr(Client, "disconnect", lambda client: None)
        monkeypatch.setattr(Client, "getReqId", lambda client: wire.next_id())
        for name in dir(Client):
            if re.match("(req|place|cancel|exercise|update|replace|set|verify|query)[A-Z]", name) and name not in (
                "updateReqId", "setConnectOptions", "setOptionalCapabilities",
            ):  # fmt: skip
                monkeypatch.setattr(Client, name, lambda client, *a, _n=name, **k: wire.receive(client, _n, *a))
        self.ids = 100

    def next_id(self):
        self.ids += 1
        return self.ids

    def receive(self, client, name, *args):
        self.sent.append(name)
        tws = client.wrapper
        if name == "reqContractDetails":
            request, contract = args
            if contract.secType == "OPT" and self.refusal:
                tws.error(request, self.refusal, "refused", "")
                return
            for details in FakeIB().reqContractDetails(contract):
                tws.contractDetails(request, details)
            tws.contractDetailsEnd(request)
        elif name == "reqSecDefOptParams":
            tws.securityDefinitionOptionParameter(args[0], "SMART", 1, "SPY", "100", EXPIRIES, [95.0, 105.0])
            tws.securityDefinitionOptionParameterEnd(args[0])
        elif name == "reqMktData":
            self.streams[args[0]] = args[1]
        elif name == "cancelMktData":
            del self.streams[args[0]]
        else:
            assert name == "reqMarketDataType"

    def desk(self):
        ib = ibkr.connect()
        ib._ib.RequestTimeout = 1  # ib_async 2.1 takes code 321 for a warning and goes on waiting
        ib._ib.sleep = lambda seconds: self.sleep(ib._ib.wrapper, seconds)
        return CheckedDesk(ib, clock=lambda: self.now)

    def sleep(self, tws, seconds):
        """Sends delayed prices (ticks 66 to 68 and 83), with or without a word about their type."""
        self.now += timedelta(seconds=seconds)
        for request, contract in self.streams.items():
            if self.types:
                tws.marketDataType(request, 3)
            if contract.secType == "STK":
                tws.priceSizeTick(request, 68, 100.0, 1.0)
                continue
            tws.priceSizeTick(request, 66, 1.0, 5.0)
            tws.priceSizeTick(request, 67, 1.1, 6.0)
            tws.tickSize(request, 27 if contract.right == "C" else 28, 80.0)
            tws.tickOptionComputation(request, 83, 0, 0.2, 0.5, 1.0, 0.0, 0.01, 0.1, -0.05, 100.0)
        for ticker in tws.pendingTickers:
            ticker.time = self.now

    def run(self, root):
        said = []
        return ibkr.run(self.desk(), [SPY], days=(9, 25), root=root, say=said.append), "\n".join(said)


def test_only_market_data_messages_reach_tws(tmp_path, monkeypatch):
    """The whole way with the real ib_async, connection included: neither orders nor positions are touched."""
    wire = Wire(monkeypatch)
    code, said = wire.run(tmp_path)
    got = storage.read_chains("SPY", root=tmp_path)
    assert code == 0 and len(got) == 20 and (got["quote_type"] == "delayed").all(), said
    assert (got["underlying_quote_type"] == "delayed").all() and (got["quote_delay"] == "15-20 min").all()
    assert set(wire.sent) == {
        "reqMarketDataType", "reqContractDetails", "reqSecDefOptParams", "reqMktData", "cancelMktData"
    }  # fmt: skip


def test_prices_without_a_reported_type_are_never_stored(tmp_path, monkeypatch):
    """ib_async 2.1 calls a price live until TWS says otherwise."""
    wire = Wire(monkeypatch)
    wire.types = False
    code, said = wire.run(tmp_path)
    assert code == 1 and "quote type of the underlying unknown" in said and not list(tmp_path.rglob("*.parquet"))


@pytest.mark.parametrize("refusal, unlisted", [(200, 8), (100, None), (321, None), (162, None)])
def test_a_refused_lookup_is_not_an_empty_one(tmp_path, monkeypatch, refusal, unlisted):
    """Only code 200 means that a contract does not exist."""
    wire = Wire(monkeypatch)
    wire.refusal = refusal
    code, said = wire.run(tmp_path)
    assert code == 1 and ("no answer about 8 contracts" in said) == (unlisted is None)
    assert ("no strikes between" in said) == (unlisted is not None)


def test_every_other_message_to_tws_is_blocked(monkeypatch):
    """Whoever sends it, our code or ib_async itself."""
    monkeypatch.setattr(IB, "connect", lambda self, *a, **k: None)
    client = ibkr.connect()._ib.client
    free = {  # the start and end of the connection, and functions that send nothing
        "connect", "connectAsync", "connectionState", "connectionStats", "disconnect", "getAccounts", "getReqId",
        "isConnected", "isReady", "reset", "run", "send", "sendMsg", "sendProto", "serverVersion", "setConnectOptions",
        "setOptionalCapabilities", "startApi", "startupError", "transportState", "updateReqId",
        "reqMarketDataType", "reqContractDetails", "reqSecDefOptParams", "reqMktData", "cancelMktData",
    }  # fmt: skip
    others = [n for n in dir(Client) if not n.startswith("_") and callable(getattr(Client, n)) and n not in free]
    assert len(others) > 60 and {"placeOrder", "reqPositions", "reqAutoOpenOrders", "exerciseOptions"} <= set(others)
    for name in others:
        with pytest.raises(PermissionError, match=name):
            getattr(client, name)(1)


def test_client_zero_is_refused(monkeypatch):
    """For client 0 ib_async asks TWS for the orders that were entered by hand."""
    wire = Wire(monkeypatch)
    with pytest.raises(ValueError, match="client id"):
        ibkr.connect(client_id=0)
    assert ibkr.connect(client_id=1)
    with pytest.raises(SystemExit) as stopped:  # refused as a wrong argument, before anything starts
        cli.main(["capture", "SPY", "--client-id", "0", "--dry-run"])
    assert stopped.value.code == 2 and not wire.sent


# --- the plan


def test_nearest_expiries():
    today = date(2026, 12, 21)
    listed = {today + timedelta(days=d) for d in (-3, 2, 9, 11, 30, 60)}

    def chosen(*days):
        return [(e - today).days for e in ibkr.nearest_expiries(listed, today, days)]

    assert chosen(7, 14, 30, 45, 60, 90) == [9, 11, 30, 60]  # 45 is as close to 30 as to 60: the earlier one
    assert ibkr.nearest_expiries({today, today + timedelta(days=2)}, today, [0]) == [today]  # expires today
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
    [(100.0, 98.0, 99.0, 100.0), (-1.0, 98.0, 99.0, 98.5), (np.nan, 98.0, np.nan, 97.0), (0.0, -1.0, 99.0, 97.0),
     (np.nan, 0.0, 99.0, 97.0), (np.nan, 98.0, 0.0, 97.0)],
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


def index(fake, symbol):
    """Turns the stock of the fake into an index."""
    c = fake.stock.contract
    c.symbol, c.secType, c.exchange = symbol, "IND", "CBOE"


def test_index_uses_all_its_classes():
    fake = FakeIB(strikes=(100.0,))
    index(fake, "SPX")
    fake.chains = [fake.chain("SPX", ["20270115"], "CBOE"), fake.chain("SPXW", EXPIRIES, "CBOE")]
    plan = make(fake).plan(ibkr.Underlying("SPX", "IND", "CBOE"), days=(9, 25))
    assert [(d.contract.lastTradeDateOrContractMonth, d.contract.tradingClass) for d in plan.contracts[::2]] == [
        ("20261230", "SPXW"), ("20270115", "SPX"), ("20270115", "SPXW")
    ]  # fmt: skip


def flat(price=100.0, **settings):
    """A stock whose price does not move."""
    fake = FakeIB(**settings)
    fake.spot = lambda: price
    return fake


def test_strikes_at_the_edge_of_the_range_belong_to_it():
    plan = make(flat(strikes=(74.9, 75.0, 100.0, 125.0, 125.1))).plan(SPY, days=(9,), strikes=(0.75, 1.25))
    assert {d.contract.strike for d in plan.contracts} == {75.0, 100.0, 125.0}
    plan = make(flat(strikes=(75.0, 125.0), listed=())).plan
    with pytest.raises(ValueError, match="no strikes"):
        plan(SPY, days=(9,), strikes=(0.75, 1.25))
    plan = make(flat(strikes=(75.0, 100.0, 125.0), listed=(100.0,))).plan(SPY, days=(9,), strikes=(0.75, 1.25))
    assert (plan.requested, plan.unlisted) == (6, 4)


def test_listed_strikes_missing_from_the_overview_are_taken_too(tmp_path):
    fake = flat(strikes=(95.0, 100.0), listed=(95.0, 97.5))
    assert run(fake, tmp_path, days=(9,))[0] == 0
    got = storage.read_chains("SPY", root=tmp_path)
    assert set(got["strike"]) == {95.0, 97.5}  # 100 is planned but not listed, 97.5 the other way round
    assert (got["contracts_requested"] == 6).all() and (got["contracts_unlisted"] == 2).all()


def test_smart_routing_is_preferred():
    """An index has its own exchange, but its options may trade on several: then the best quote of all counts."""
    fake = flat()
    index(fake, "XSP")
    fake.chains = [fake.chain("XSP", exchange="CBOE"), fake.chain("XSP")]
    plan = make(fake).plan(ibkr.Underlying("XSP", "IND", "CBOE"), days=(9,))
    assert {d.contract.exchange for d in plan.contracts} == {"SMART"} and len(fake.calls) == 1


@pytest.mark.parametrize("symbol, classes, taken", [
    ("BRK B", ["BRKB", "2BRKB"], ["BRKB"]),
    ("BRK.B", ["BRKB", "2BRKB"], ["BRKB"]),
    ("ABC", ["XYZ"], ["XYZ"]),  # none has the symbol's name: better all than none
])  # fmt: skip
def test_classes_of_the_underlying(symbol, classes, taken):
    fake = flat()
    fake.stock.contract.symbol = symbol
    fake.chains = [fake.chain(c) for c in classes]
    make(fake).plan(ibkr.Underlying(symbol), days=(9,))
    assert [c for _, c in fake.calls] == taken


def test_multiplier_is_that_of_the_contract(tmp_path):
    fake = flat()
    fake.chains = [OptionChain("SMART", 1, "SPY", "10", EXPIRIES, [100.0])]
    run(fake, tmp_path)
    assert (storage.read_chains("SPY", root=tmp_path)["multiplier"] == 10).all()


def test_ambiguous_or_empty_requests_are_errors(tmp_path):
    fake = flat()
    real = fake.reqContractDetails
    fake.reqContractDetails = lambda c: real(c) * (2 if c.secType == "STK" else 1)
    code, said = run(fake, tmp_path)
    assert code == 1 and "knows 2 such contracts" in said
    code, said = run(flat(), tmp_path, strikes=(0.96, 0.99))
    assert code == 1 and "no strikes between 96 and 99" in said


def test_contracts_that_do_not_exist_are_counted_apart(tmp_path):
    fake = FakeIB(listed=(95.0, 100.0, 105.0))
    code, said = run(fake, tmp_path)
    got = storage.read_chains("SPY", root=tmp_path)
    # 90 is out of range by the time the price is known, 110 is planned but not listed
    assert (got["contracts_requested"] == 16).all() and (got["contracts_unlisted"] == 4).all()
    assert (got["contracts_received"] == 12).all() and len(got) == 12
    assert code == 0 and "12 of 12 contracts" in said
    assert "12 contracts to download, 16 planned, 4 not listed" in said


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
    assert run(fake, dry_run=True)[0] == 1  # the dry run tells too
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


@pytest.mark.parametrize("big", [0, 1, 2])
def test_the_limit_holds_for_every_underlying(tmp_path, big):
    """Whichever of them is too big, nothing starts."""
    desk = make(FakeIB())
    real, planned = desk.plan, []

    def plan(u, days, strikes):
        planned.append(u)
        return real(u, days, strikes if len(planned) - 1 == big else (0.99, 1.01))

    desk.plan = plan
    said = []
    code = ibkr.run(desk, [SPY] * 3, days=(9,), strikes=(0.8, 1.2), max_contracts=4, root=tmp_path, say=said.append)
    assert code == 2 and len(planned) == 3 and not desk.ib._ib.quoted and "Nothing was downloaded." in said
    assert sum("more than the limit" in line for line in said) == 1


def test_no_range_is_suggested_if_none_fits():
    said = run(flat(strikes=(100.0,)), days=(9, 25), max_contracts=1)[1]
    assert "4 contracts are more than the limit of 1" in said and "would fit" not in said


def test_limit_itself_is_allowed(tmp_path):
    assert run(FakeIB(), tmp_path, max_contracts=16)[0] == 0
    assert run(FakeIB(), tmp_path / "b", max_contracts=15)[0] == 2
    # contracts that do not exist cost nothing and do not count
    assert run(FakeIB(listed=(95.0, 100.0, 105.0)), tmp_path / "c", max_contracts=12)[0] == 0


def test_dry_run_requests_no_option_price(tmp_path):
    fake = FakeIB()
    code, said = run(fake, tmp_path, dry_run=True)
    assert code == 0 and not fake.quoted and not list(tmp_path.rglob("*"))
    assert "2026-12-30 (9d), 2027-01-15 (25d)" in said and "16 contracts to download" in said
    assert "at most about 0 min 40 s" in run(FakeIB(), dry_run=True, lines=5)[1]  # 16 contracts, 4 at a time, 10 s


# --- the download


LAST = {
    "bid": ({"bid": 1.0}, "bid", 1.0),
    "ask": ({"ask": 1.1}, "ask", 1.1),
    "interest": ({"callOpenInterest": 80.0, "putOpenInterest": 80.0}, "open_interest", 80),
    "greeks": ({"modelGreeks": OptionComputation(0, impliedVol=0.2)}, "iv", 0.2),
    "type": ({"marketDataType": 3}, "quote_type", "delayed"),
}


@pytest.mark.parametrize("last", LAST)
def test_a_contract_stays_open_until_its_last_value(tmp_path, last):
    """Whichever value comes last, it is in the row."""
    news, column, value = LAST[last]
    fake = flat()
    empty = {name: None if name in ("modelGreeks", "marketDataType") else np.nan for name in news}
    fake.changes = {(k, r): empty for k in fake.strikes for r in "CP"}
    fake.later = [(6.0, news)]
    assert run(fake, tmp_path)[0] == 0
    got = storage.read_chains("SPY", root=tmp_path)
    assert got[column].to_list() == [value] * 20


def test_a_changing_quote_is_stored_with_the_underlying_of_its_last_change(tmp_path):
    """Bid and ask move at 3 s, the volatility arrives at 5 s: price, time and underlying are those of 3 s."""
    fake = FakeIB()
    fake.changes = {(k, r): {"modelGreeks": None} for k in fake.strikes for r in "CP"}
    fake.later = [(3.0, {"bid": 2.0, "ask": 2.2}), (5.0, {"modelGreeks": OptionComputation(0, impliedVol=0.3)})]
    run(fake, tmp_path)
    got = storage.read_chains("SPY", root=tmp_path)
    seconds = (got["quote_time"] - pd.Timestamp(NOON)).dt.total_seconds()
    assert (got["bid"] == 2.0).all() and (got["ask"] == 2.2).all() and (got["iv"] == 0.3).all()
    assert seconds.between(3.0, 3.5).all()
    np.testing.assert_allclose(got["underlying_last"], 100 + seconds / 100, atol=1e-3)


@pytest.mark.parametrize("side, other", [("bid", "ask"), ("ask", "bid")])
def test_one_sided_quote_is_stored(tmp_path, side, other):
    fake = flat()
    fake.changes = {(k, r): {other: np.nan} for k in fake.strikes for r in "CP"}
    assert run(fake, tmp_path)[0] == 0
    got = storage.read_chains("SPY", root=tmp_path)
    assert got[side].notna().all() and got[other].isna().all()


def test_chain_is_dated_by_its_start(tmp_path):
    fake = flat(delay=5.0)
    desk = make(fake, lines=3)
    plan = desk.plan(SPY, days=(9,))
    start = fake.now
    desk.capture(plan, tmp_path)
    got = storage.read_chains("SPY", root=tmp_path)
    assert (fake.now - start).total_seconds() > 20
    assert (got["captured_at"] == pd.Timestamp(start.replace(microsecond=0))).all()


def test_connection_lost_within_a_request(tmp_path):
    fake = flat()
    real = fake.reqMktData

    def request(contract, ticks=""):
        if len(fake.quoted) == 12:
            fake.up = False
        return real(contract, ticks)

    fake.reqMktData = request
    code, said = run(fake, tmp_path, lines=5)
    assert code == 1 and re.search(r"SPY: \d+ of 20 contracts", said) and "connection lost" in said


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


def test_option_and_underlying_keep_their_own_times(tmp_path):
    """The stock moves only every 7 seconds: its time is that of its last move, the option's that of the option."""
    fake = FakeIB(delay=2.0)
    fake.stock_every = 7.0
    assert run(fake, tmp_path, lines=2)[0] == 0
    got = storage.read_chains("SPY", root=tmp_path)
    age = (got["quote_time"] - got["underlying_quote_time"]).dt.total_seconds()
    assert age.min() >= 0 and 4 < age.max() < 7.2 and got["quote_time"].nunique() == 16
    moved = (got["underlying_quote_time"] - pd.Timestamp(NOON)).dt.total_seconds()
    np.testing.assert_allclose(got["underlying_last"], 100 + moved / 100, atol=1e-3)


def test_all_prices_of_the_underlying_are_stored_as_they_are(tmp_path):
    fake = flat()
    fake.stock_quote = {"last": 100.25, "bid": 99.5, "ask": 101.5}
    run(fake, tmp_path)
    got = storage.read_chains("SPY", root=tmp_path)
    prices = got[["underlying_bid", "underlying_ask", "underlying_last"]].drop_duplicates()
    assert prices.to_numpy().tolist() == [[99.5, 101.5, 100.25]]


def test_an_underlying_without_a_price_has_no_time_either(tmp_path):
    """Strikes are then chosen from yesterday's close, which is not a quote."""
    fake = FakeIB()
    fake.stock_quote = {"last": np.nan, "close": 100.0}
    run(fake, tmp_path)
    got = storage.read_chains("SPY", root=tmp_path)
    names = ["bid", "ask", "last", "quote_time", "quote_time_basis"]
    assert len(got) == 20 and got[[f"underlying_{n}" for n in names]].isna().all().all()


def stored(fake, root, **settings):
    """The rows of one capture."""
    symbol = fake.stock.contract.symbol
    code, said = run(fake, root, **settings)
    assert code == 0, said
    return storage.read_chains(symbol, root=root)


def test_the_spelling_of_the_answers_does_not_matter(tmp_path):
    """TWS may write CALL for C and add a time to the last trading day."""
    plain, wordy = flat(), flat()
    for fake in (plain, wordy):
        fake.changes[(100.0, "P")] = {"putOpenInterest": 33.0}
    wordy.rights = ("CALL", "PUT")
    real = wordy.reqContractDetails

    def details(contract):
        found = real(contract)
        for d in found if contract.secType == "OPT" else []:
            d.contract.lastTradeDateOrContractMonth += " 15:00 US/Central"
        return found

    wordy.reqContractDetails = details
    pd.testing.assert_frame_equal(stored(plain, tmp_path / "a"), stored(wordy, tmp_path / "b"))


def test_another_currency_from_the_request_to_the_row(tmp_path):
    """The fake refuses every lookup in a currency other than that of the stock."""
    fake = flat()
    fake.stock.contract.symbol, fake.stock.contract.currency = "SAP", "EUR"
    fake.chains = [fake.chain("SAP")]
    got = stored(fake, tmp_path, underlyings=(ibkr.Underlying("SAP", currency="EUR"),))
    assert set(got["currency"]) == {"EUR"}


def test_every_row_belongs_to_one_requested_contract(tmp_path):
    fake = flat()
    plan = make(fake).plan(SPY, days=(9, 25))
    assert fake.quoted == []
    make(fake).capture(plan, tmp_path)
    planned = [d.contract for d in plan.contracts]
    assert [c.conId for c in fake.quoted] == [c.conId for c in planned]  # in the planned order
    got = storage.read_chains("SPY", root=tmp_path)
    rows = {r.contract_id: (f"{r.expiry:%Y%m%d}", r.strike, r.right) for r in got.itertuples()}
    assert rows == {c.conId: (c.lastTradeDateOrContractMonth, c.strike, c.right) for c in planned}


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
    fake.changes[(110.0, "C")] = {
        "modelGreeks": OptionComputation(0, impliedVol=0.2, delta=-1.7e308, theta=-1.7e308, undPrice=-1.7e308)
    }
    run(fake, tmp_path)
    got = storage.read_chains("SPY", root=tmp_path).set_index(["expiry", "strike", "right"]).sort_index()
    row = got.loc[(pd.Timestamp("2026-12-30"), 95.0, "C")]
    expected = {
        "bid": 1.0, "ask": 1.1, "bid_size": 5, "ask_size": 6, "volume": 7, "open_interest": 80, "iv": 0.2,
        "delta": 0.5, "gamma": 0.01, "theta": -0.05, "vega": 0.1, "iv_basis": "model", "multiplier": 100,
        "currency": "USD", "trading_class": "SPY", "quote_time_basis": "received", "quote_issues": "",
        "underlying_quote_time_basis": "received", "iv_underlying_price": 99.5,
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
    assert got.loc[(slice(None), 105.0, "C"), "open_interest"].to_list() == [0, 0]
    assert got.loc[(slice(None), 110.0, "C"), ["delta", "theta", "iv_underlying_price"]].isna().all().all()
    assert got.loc[(slice(None), 110.0, "C"), "iv"].to_list() == [0.2, 0.2]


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


@pytest.mark.parametrize("stock, stock_name", [(1, "live"), (3, "delayed")])
@pytest.mark.parametrize("number, name", [(1, "live"), (2, "frozen"), (3, "delayed"), (4, "delayed_frozen")])
def test_quote_type_is_the_reported_one(tmp_path, number, name, stock, stock_name):
    fake = FakeIB()
    fake.option_type, fake.stock_type = number, stock
    run(fake, tmp_path)
    got = storage.read_chains("SPY", root=tmp_path)
    assert fake.asked_type == 3  # delayed where there is no subscription
    assert (got["quote_type"] == name).all() and (got["underlying_quote_type"] == stock_name).all()
    assert (got["quote_delay"] == storage.QUOTE_DELAYS[name]).all()
    assert (got["underlying_quote_delay"] == storage.QUOTE_DELAYS[stock_name]).all()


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


def lose_server_for_a_while(fake):
    fake.errorEvent.emit(-1, 2110, "Connectivity between TWS and server is broken", None)


@pytest.mark.parametrize("lose", [lose_socket, lose_server, lose_server_for_a_while])
def test_lost_connection_leaves_a_visibly_incomplete_chain(tmp_path, lose):
    fake = FakeIB(delay=2.0)
    fake.at = [(NOON + timedelta(seconds=9), lambda: lose(fake))]
    code, said = run(fake, tmp_path, lines=3, underlyings=(SPY,))
    got = storage.read_chains("SPY", root=tmp_path)
    assert 0 < len(got) < 16 and (got["contracts_received"] == len(got)).all()
    assert (got["contracts_requested"] == 16).all() and (got["contracts_unlisted"] == 0).all()
    assert code == 1 and f"incomplete: {16 - len(got)} connection lost or no answer" in said
    assert got["bid"].notna().all()


@pytest.mark.parametrize("lose", [lose_socket, lose_server, lose_server_for_a_while])
def test_nothing_goes_on_after_a_lost_connection(tmp_path, lose):
    """No request, no waiting, and the loss is the reason that is named."""
    fake = FakeIB()
    desk = make(fake)
    fake.stock_type = None  # so that the capture waits for the type of the underlying's price
    plan = desk.plan(SPY, days=(9,))
    fake.at = [(fake.now + timedelta(seconds=1), lambda: lose(fake))]
    result = desk.capture(plan, tmp_path)
    assert result.seconds < 1.5 and dict(result.problems) == {"connection lost or no answer": plan.to_download}
    asked = len(fake.calls)
    with pytest.raises(ConnectionError):
        desk.plan(SPY)
    assert len(fake.calls) == asked and not fake.quoted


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
    assert run(fake, underlyings=(ibkr.Underlying("TYPO"), SPY), dry_run=True)[0] == 1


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
    assert ibkr.WAIT <= (fake.now - NOON).total_seconds() < ibkr.WAIT + 1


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


def test_all_captures_of_a_computer_share_one_lock(tmp_path):
    """The command names no lock file, so two of its processes must agree on one."""
    env = {**os.environ, "TMPDIR": str(tmp_path), "TEMP": str(tmp_path), "TMP": str(tmp_path)}
    inner = "from quantdesk import ibkr\nwith ibkr.single_capture(): print('free')"
    outer = (
        "import subprocess, sys; from quantdesk import ibkr\n"
        "with ibkr.single_capture(): done = subprocess.run([sys.executable, '-c', sys.argv[1]], capture_output=True)\n"
        "print(done.returncode, b'another capture' in done.stderr)"
    )
    done = subprocess.run([sys.executable, "-c", outer, inner], env=env, capture_output=True, text=True, timeout=90)
    assert done.stdout.split() == ["1", "True"], done.stderr


def test_a_crashed_capture_leaves_no_lock(tmp_path):
    lock = tmp_path / "lock"
    code = (
        "import os, sys; from pathlib import Path; from quantdesk import ibkr\n"
        "with ibkr.single_capture(Path(sys.argv[1])): os._exit(9)"
    )
    assert subprocess.run([sys.executable, "-c", code, str(lock)], timeout=60).returncode == 9
    with ibkr.single_capture(lock):
        pass


@pytest.mark.parametrize("theta, vega, price", [(1, 1, 100), (365 / 252, 1, 100), (365, 100, 6900)])
def test_unit_check_finds_the_units(theta, vega, price):
    """A source with another interest rate and a dividend, in three kinds of units."""
    day, rows = date(2026, 12, 21), []
    for days in (2, 3, 4, 5, 30, 60):
        for strike in np.arange(90, 111, 1.0 if days > 14 else 0.1) * price / 100:
            for right, kind in (("C", "call"), ("P", "put")):
                g = options.greeks(price, strike, days / 365, 0.02, 0.2, kind)
                rows.append(
                    {"expiry": day + timedelta(days=days), "strike": strike, "right": right, "iv": 0.2, **g,
                     "underlying_last": float(price), "underlying_bid": None, "underlying_ask": None}
                )  # fmt: skip
    q = pd.DataFrame(rows)
    q[["theta", "vega"]] *= [theta, vega]
    # in the last days hours matter, so the theta of such options says nothing about units
    q.loc[q["expiry"] < day + timedelta(days=14), "theta"] *= 5
    got = ibkr.unit_check(q, day)
    assert got["theta"] == pytest.approx(theta, rel=0.05) and got["vega"] == pytest.approx(vega, rel=0.05)
    assert ibkr.unit_check(q[q["right"] == "C"], day) is None
    q["underlying_last"], q["underlying_bid"], q["underlying_ask"] = None, price * 0.999, price * 1.001
    assert ibkr.unit_check(q, day)["vega"] == pytest.approx(vega, rel=0.05)

    # one wild value on each side changes nothing, and fewer than three options on a side are no evidence
    used = q[q["delta"].abs().between(0.4, 0.6) & (q["expiry"] == day + timedelta(days=30))]
    wild = used.copy()
    wild.loc[wild.groupby("right").head(1).index, ["theta", "vega"]] *= 1000
    calm, shaken = ibkr.unit_check(used, day), ibkr.unit_check(wild, day)
    assert shaken == pytest.approx(calm, rel=0.05)
    for few in ("C", "P"):
        less = pd.concat([used[used["right"] != few], used[used["right"] == few].head(2)])
        assert ibkr.unit_check(less, day) is None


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
    cli.main(["capture", "SPY", "--lines", "50", "--rate", "7", "--port", "4002", "--host", "tws", "--client-id", "3"])
    assert seen["desk"].lines == 50 and seen["connect"] == ("tws", 4002, 3, 7)
    seen.clear()
    with ibkr.single_capture():
        assert cli.main(["capture", "SPY"]) == 1
    assert not seen and "another capture is still running" in capsys.readouterr().err  # not even connected
    for wrong in (
        ["--strikes", "1.1", "0.9"], ["--strikes", "1", "1"], ["--days", "-1"], ["--lines", "1"],
        ["--lines", "2", "QQQ"], ["SPY"],
    ):  # fmt: skip
        with pytest.raises(SystemExit):
            cli.main(["capture", "SPY", *wrong] if wrong[-1] != "QQQ" else ["capture", "SPY", "QQQ", "--lines", "2"])
    monkeypatch.delenv(storage.ENV_VAR)
    with pytest.raises(SystemExit):
        cli.main(["capture", "SPY"])
    assert "no data folder" in capsys.readouterr().err


def test_exit_code_reaches_the_shell(tmp_path):
    """A scheduled task sees only the exit code."""
    env = {**os.environ, "TMPDIR": str(tmp_path), "TEMP": str(tmp_path), "TMP": str(tmp_path)}
    command = [sys.executable, "-m", "quantdesk.cli", "capture", "SPY", "--dry-run", "--port", "1"]
    done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=90)
    assert done.returncode == 1 and "Is TWS running" in done.stderr


def test_no_connection_gives_a_readable_error(tmp_path, monkeypatch, capsys):
    def refuse(*args):
        raise ConnectionRefusedError("refused")

    monkeypatch.setattr(ibkr, "connect", refuse)
    monkeypatch.setattr(ibkr.tempfile, "gettempdir", lambda: str(tmp_path))
    assert cli.main(["capture", "SPY", "--dry-run"]) == 1
    assert "Is TWS running" in capsys.readouterr().err
