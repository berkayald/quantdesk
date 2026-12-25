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
SPX = ibkr.Underlying("SPX", "IND", "CBOE")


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
        assert plan.requested == plan.unlisted + plan.to_download and not plan.skipped
        assert len(plan.recorded) + len(plan.distances) <= plan.to_download and plan.unanswered >= 0
        assert len(plan.recorded) + len(plan.new) == len(plan.contracts) == plan.to_download - plan.unanswered
        assert len({d.contract.conId for d in plan.contracts}) == len(plan.contracts)
        return plan

    def capture(self, plan, root=None):
        result = super().capture(plan, root)
        assert result.received + sum(result.problems.values()) == plan.to_download
        assert result.complete == (not result.problems)
        assert plan.unanswered >= 0 and len(plan.contracts) + plan.skipped + plan.unanswered == plan.to_download
        return result


def make(fake, **settings):
    return CheckedDesk(ibkr.ReadOnly(fake), clock=lambda: fake.now, **settings)


@pytest.fixture(autouse=True)
def no_data_folder(monkeypatch):
    monkeypatch.delenv(storage.ENV_VAR, raising=False)


def run(fake, root=None, days=(9, 25), underlyings=(SPY,), lines=80, **settings):
    """A narrow range and a fine grid, unless a test is about them."""
    said = []
    settings = {"strikes": (0.9, 1.1), "steps": {"SPY": 0.5}, **settings}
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
    plan = make(fake).plan(SPY, days=(7, 30), strikes=(0.9, 1.1))
    assert plan.expiries == {date(2026, 12, 30): "SPY", date(2027, 1, 15): "SPY"}
    assert fake.calls == [("20261230", "SPY"), ("20270115", "SPY")]  # not 2SPY
    assert {d.contract.strike for d in plan.contracts} == {100.0, 110.0} | ({90.0} if plan.price <= 100 else set())
    assert plan.requested == len(plan.contracts) and plan.unlisted == 0 and not fake.quoted


def test_days_are_counted_from_the_date_at_the_exchange():
    """20:00 in New York on the 21st is already the 22nd in UTC. 5 days on, the 23rd is closer than the 30th."""
    fake = FakeIB()
    fake.now = fake.start = datetime(2026, 12, 22, 1, 0, tzinfo=timezone.utc)
    assert make(fake).plan(SPY, days=(5,)).expiries == {date(2026, 12, 23): "SPY"}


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


@pytest.mark.parametrize("order", [1, -1])
def test_an_expiry_has_one_class_only(tmp_path, order):
    """SPX and SPXW can share a date but settle differently: SPX comes first, and the class is named."""
    fake = flat(strikes=(100.0,))
    index(fake, "SPX")
    fake.chains = [fake.chain("SPX", ["20270115"], "CBOE"), fake.chain("SPXW", EXPIRIES, "CBOE")][::order]
    code, said = run(fake, tmp_path, underlyings=(SPX,))
    got = storage.read_chains("SPX", root=tmp_path)
    assert list(zip(got["expiry"].dt.strftime("%m%d"), got["trading_class"], strict=True))[::2] == [
        ("1230", "SPXW"), ("0115", "SPX")
    ]  # fmt: skip
    assert code == 0 and "2026-12-30 (9d) SPXW, 2027-01-15 (25d) SPX" in said
    # by default everything is SPX, even though SPXW has more monthly dates
    plan = make(fake).plan(SPX)
    assert plan.expiries == {date(2027, 1, 15): "SPX"}


def flat(price=100.0, **settings):
    """A stock whose price does not move."""
    fake = FakeIB(**settings)
    fake.spot = lambda: price
    return fake


def test_strikes_at_the_edge_of_the_range_belong_to_it():
    plan = make(flat(strikes=(74.9, 75.0, 100.0, 125.0, 125.1))).plan(SPY, days=(9,), strikes=(0.75, 1.25))
    assert {d.contract.strike for d in plan.contracts} == {75.0, 100.0, 125.0}
    plan = make(flat(strikes=(85.0, 115.0))).plan(SPY, days=(9,))  # 1.15 * 100 is 114.99999999999999
    assert {d.contract.strike for d in plan.contracts} == {85.0, 115.0}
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


# --- monthly expiries, a fixed grid, and contracts followed to their end


def third_friday(year, month):
    """Counted day by day, unlike the package."""
    days = (date(year, month, d) for d in range(1, 29))
    return [d for d in days if d.strftime("%a") == "Fri" or d.weekday() == 4][2]


def test_monthly_expiries_are_third_fridays_or_the_trading_day_before():
    today = date(2026, 1, 2)
    every_day = [today + timedelta(days=d) for d in range(720)]
    months = [(2026 + m // 12, m % 12 + 1) for m in range(23)]
    fridays = [third_friday(*m) for m in months]
    assert fridays[:3] == [date(2026, 1, 16), date(2026, 2, 20), date(2026, 3, 20)]  # from the calendar
    assert ibkr.monthly_expiries(every_day, today)[:23] == fridays
    thursdays = [f - timedelta(days=1) for f in fridays]
    assert ibkr.monthly_expiries([d for d in every_day if d not in fridays], today)[:23] == thursdays  # SPX
    good_friday = date(2025, 4, 18)  # a third Friday without trading
    listed = [date(2025, 4, d) for d in range(14, 26) if d != good_friday.day] + [date(2025, 5, 16)]
    assert ibkr.monthly_expiries(listed, date(2025, 4, 1)) == [date(2025, 4, 17), date(2025, 5, 16)]
    # settled in the morning before a holiday: 18 June 2027 is one, so SPX stops trading on Wednesday the 16th
    for n, friday in enumerate(fridays):
        spx = [f - timedelta(days=2 if f == friday else 1) for f in fridays]
        assert ibkr.monthly_expiries(spx, today) == spx, n
    assert ibkr.monthly_expiries(every_day, fridays[0])[0] == fridays[0]  # the last trading day still counts
    assert ibkr.monthly_expiries(every_day, fridays[0] + timedelta(days=1))[0] == fridays[1]
    assert ibkr.monthly_expiries([date(2026, 1, 9), date(2026, 1, 23), date(2026, 1, 13)], today) == []


MONTHLY = [f"{third_friday(2027, m):%Y%m%d}" for m in range(1, 8)]


def test_defaults_are_four_monthly_expiries_and_a_fixed_grid(tmp_path):
    fake = flat(price=101.0, strikes=np.arange(50.0, 151.0))
    weekly = [f"{date(2026, 12, 23) + timedelta(days=7 * i):%Y%m%d}" for i in range(30)]
    fake.chains = [fake.chain("SPY", sorted({*MONTHLY, *weekly}))]
    said = []
    assert ibkr.run(make(fake), [SPY], root=tmp_path, say=said.append) == 0
    got = storage.read_chains("SPY", root=tmp_path)
    assert sorted(got["expiry"].dt.strftime("%Y%m%d").unique()) == MONTHLY[:4]
    # 85% to 115% of 101 is 85.85 to 116.15
    assert set(got["strike"]) == {90.0, 95.0, 100.0, 105.0, 110.0, 115.0} and len(got) == 4 * 6 * 2
    assert "multiple of 5 from 85.85 to 116.15" in "\n".join(said)


def test_a_holiday_on_the_third_friday_costs_no_month():
    fake = flat()
    index(fake, "SPX")
    dates = ["20270520", "20270616", "20270715", "20270819", "20270916"]
    fake.chains = [fake.chain("SPX", dates, "CBOE")]
    assert [f"{e:%Y%m%d}" for e in make(fake).plan(SPX).expiries] == dates[:4]
    assert "month in between" not in run(fake, days=None, underlyings=(SPX,), dry_run=True)[1]
    fake.chains = [fake.chain("SPX", [d for d in dates if d[4:6] != "06"], "CBOE")]
    code, said = run(fake, days=None, underlyings=(SPX,), dry_run=True)
    assert code == 0 and "month in between" in said  # never silently


@pytest.mark.parametrize("start", range(1, 13))
def test_a_missing_month_is_named_in_every_season(start):
    """Four months in a row have no gap, also across the new year; one missing month inside is always named."""
    fake = flat()
    fake.now = fake.start = datetime(2027, start, 1, 17, 0, tzinfo=timezone.utc)
    months = [(2027 + m // 12, m % 12 + 1) for m in range(start - 1, start + 4)]
    fridays = [f"{third_friday(*m):%Y%m%d}" for m in months]
    for missing in ((), (1,), (2,), (3,), (1, 2), (1, 2, 3)):
        listed = [f for i, f in enumerate(fridays) if i not in missing]
        fake.chains = [fake.chain("SPY", listed)]
        said = run(fake, days=None, dry_run=True)[1]
        assert all(f"{f[:4]}-{f[4:6]}-{f[6:]}" in said for f in listed[:4])
        assert ("month in between" in said) == bool(missing)
        # chosen by days, far apart is what was asked for
        assert "month in between" not in run(fake, days=(1, 130), dry_run=True)[1]


def test_a_month_is_over_after_its_last_trading_day():
    """Whatever else is listed around the third Friday, no month is counted twice or searched again."""
    listed = [date(2027, 1, 4) + timedelta(days=i) for i in range(90)]
    january, february = date(2027, 1, 15), date(2027, 2, 19)
    for day in listed[:46]:
        first = ibkr.monthly_expiries(listed, day)[0]
        assert first == (january if day <= january else february)
        without = [d for d in listed if d not in (january, february)]
        last = january - timedelta(days=1)
        first = ibkr.monthly_expiries(without, day)[0]
        assert first == (last if day <= last else february - timedelta(days=1))


def test_the_grid_does_not_move_with_the_price():
    """Two prices a few dollars apart have the same strikes wherever their ranges overlap."""
    def strikes(price, step):
        fake = flat(price=price, strikes=np.arange(50.0, 151.0, 0.5))
        plan = make(fake).plan(SPY, days=(9,), step=step)
        return {d.contract.strike for d in plan.contracts}

    for step in (0.5, 2.5, 7.0):
        a, b = strikes(100.0, step), strikes(103.3, step)
        assert {k for k in a if 87.9 <= k <= 114.9} == {k for k in b if 87.9 <= k <= 114.9} != set()
        assert all(k % step == 0 for k in a | b)
    assert strikes(100.0, None) == set(np.arange(85.0, 115.1, 0.5))  # no step: every listed strike


@pytest.mark.parametrize("u, listed_every, prices", [
    (SPY, 1.0, (300, 690, 1200)), (SPX, 5.0, (3000, 6900, 12000)),
])  # fmt: skip
def test_defaults_stay_below_the_limit(u, listed_every, prices):
    """For prices from less than half to well above those of 2026."""
    for price in prices:
        fake = flat(price=float(price), strikes=np.arange(listed_every, 2 * price, listed_every))
        if u is SPX:
            index(fake, "SPX")
        exchange = "SMART" if u is SPY else "CBOE"
        fake.chains = [fake.chain(u.symbol, MONTHLY, exchange), fake.chain(u.symbol + "W", EXPIRIES, exchange)]
        said = []
        assert ibkr.run(make(fake), [u], dry_run=True, say=said.append) == 0
        count = int(re.search(r"(\d+) contracts to download", "\n".join(said))[1])
        assert 100 < count <= 600


def test_too_few_monthly_expiries_are_named(tmp_path):
    said = run(FakeIB(), days=None, dry_run=True)[1]
    assert "only 2 standard monthly expiries" in said
    fake = flat()
    fake.chains = [fake.chain("SPY", ["20261223", "20261230"])]
    code, said = run(fake, days=None, dry_run=True)
    assert code == 1 and "no standard monthly expiries" in said and "--days" in said
    assert run(fake, tmp_path, days=(9,))[0] == 0  # contracts recorded this way are followed all the same
    code, said = run(fake, tmp_path, days=None, dry_run=True)
    assert code == 0 and "10 of them recorded before, 0 new" in said


class Market(FakeIB):
    """One day of a market in which expired options are no longer listed."""

    def __init__(self, day, price, u):
        super().__init__(strikes=np.arange(50.0, 151.0, 2.5))
        self.now = self.start = datetime(day.year, day.month, day.day, 17, 0, tzinfo=timezone.utc)
        self.spot = lambda: price
        self.day, self.u = day, u
        exchange = "SMART"
        friday = [third_friday(2027, m) for m in range(1, 13)]
        monthly = friday
        if u is SPX:
            index(self, "SPX")
            exchange, monthly = "CBOE", [f - timedelta(days=1) for f in friday]
        near = [day + timedelta(days=d) for d in range(12)]
        dates = {u.symbol: monthly + (near if u is SPY else []), "SPXW": near + friday, "2SPY": near + friday}
        self.chains = [
            self.chain(c, [f"{d:%Y%m%d}" for d in sorted(set(dates[c])) if d >= day], exchange)
            for c in dates if c.endswith(u.symbol) or c.startswith(u.symbol)
        ]  # fmt: skip

    def reqContractDetails(self, contract):
        found = super().reqContractDetails(contract)
        if contract.secType == "OPT":
            last = datetime.strptime(contract.lastTradeDateOrContractMonth, "%Y%m%d").date()
            if last < self.day:
                raise RequestError(1, 200, "No security definition")
            if contract.tradingClass == "SPX":  # settled on the morning after the last trading day
                for d in found:
                    d.realExpirationDate = f"{last + timedelta(days=1):%Y%m%d}"
        return found


def contracts(quotes):
    terms = ["last_trade_date", "trading_class", "multiplier", "strike", "right"]
    return set(quotes[terms].itertuples(index=False, name=None))


@pytest.mark.parametrize("u", [SPY, SPX])
def test_every_contract_is_there_every_day_until_it_expires(tmp_path, u):
    """40 trading days in a row; the price rises by 20% and falls back, with a different number each day."""
    days = [d for d in (date(2027, 1, 4) + timedelta(days=i) for i in range(56)) if d.weekday() < 5]
    prices = 100 * (1 + 0.2 * np.sin(np.linspace(0, np.pi, 40)))
    assert len(days) == 40 and prices.max() / prices.min() > 1.19
    seen, sizes = {}, []
    for day, price in zip(days, prices, strict=True):
        said = []
        code = ibkr.run(make(Market(day, float(price), u)), [u], steps={"SPX": 5}, root=tmp_path, say=said.append)
        today = storage.read_chains(u.symbol, day, day, root=tmp_path)
        got = contracts(today)
        assert code == 0 and set(today["trading_class"]) == {u.symbol}, "\n".join(said)
        assert "no longer listed" not in "\n".join(said)  # an expired contract is not a surprise
        assert {c for c in seen if c[0].date() >= day} <= got, day
        assert all(c[0].date() >= day for c in got)
        low, high = 0.85 * price, 1.15 * price  # and what is in range today is there too, in all four expiries
        for expiry in sorted({c[0] for c in got})[:4]:
            assert {c[3] for c in got if c[0] == expiry} >= {k for k in range(50, 151, 5) if low <= k <= high}
        seen |= dict.fromkeys(got)
        sizes.append(len(got))
    first = contracts(storage.read_chains(u.symbol, days[0], days[0], root=tmp_path))
    ended = {c for c in first if c[0].date() <= days[-1]}
    assert len({c[0] for c in ended}) == 2 and len(first) == 4 * 7 * 2  # two expiries were followed to their end
    assert max(sizes) > sizes[0] * 1.3


def test_a_contract_is_followed_after_gaps_and_for_other_expiries(tmp_path):
    """Recorded once with --days and a fine grid, then forgotten for a week."""
    a = date(2027, 1, 4)
    run(Market(a, 100.0, SPY), tmp_path, days=(7,), strikes=(0.99, 1.03), steps={"SPY": 2.5})
    first = contracts(storage.read_chains("SPY", a, a, root=tmp_path))
    assert {c[3] for c in first} == {100.0, 102.5} and len(first) == 4
    code, said = run(Market(date(2027, 1, 7), 130.0, SPY), tmp_path, days=None, strikes=(0.99, 1.03), steps={})
    got = contracts(storage.read_chains("SPY", date(2027, 1, 7), root=tmp_path))
    assert code == 0 and first < got and {c[3] for c in got - first} == {130.0}
    assert "recorded before with 2027-01-11 SPY" in said and "4 of them recorded before, 8 new" in said
    for day, there in ((date(2027, 1, 11), True), (date(2027, 1, 12), False)):  # the last trading day and the next
        run(Market(day, 130.0, SPY), tmp_path, days=None)
        assert (first <= contracts(storage.read_chains("SPY", day, root=tmp_path))) == there


def test_other_sources_and_other_underlyings_are_not_followed(tmp_path):
    fake = flat()
    run(fake, tmp_path, days=(9,))
    q = storage.read_chains("SPY", root=tmp_path)
    given = storage.stored_contracts("SPY", "ibkr", date(2026, 12, 21), tmp_path)
    assert len(given) == len(q) == 10 and given == sorted(given)
    assert storage.stored_contracts("SPY", "ibkr", date(2026, 12, 30), tmp_path) == given  # the last trading day
    assert storage.stored_contracts("SPY", "ibkr", date(2026, 12, 31), tmp_path) == []
    assert storage.stored_contracts("SPY", "csv", date(2026, 12, 21), tmp_path) == []
    assert storage.stored_contracts("QQQ", "ibkr", date(2026, 12, 21), tmp_path) == []
    assert {type(v) for v in given[0]} == {date, str, int, float}


def second_day(fake, root, **settings):
    """A capture of 95 to 105 for one expiry on Monday, then one of ``fake`` on Tuesday."""
    run(flat(), root, days=(9,), strikes=(0.94, 1.06))
    fake.now = fake.start = NOON + timedelta(days=1)
    code, said = run(fake, root, **{"days": (8,), **settings})
    try:
        return code, said, storage.read_chains("SPY", date(2026, 12, 22), root=root)
    except FileNotFoundError:
        return code, said, None


def test_the_limit_counts_new_contracts_only(tmp_path):
    fine = np.arange(90.0, 110.5, 0.5)  # 82 contracts, 6 of them recorded before
    code, said, got = second_day(flat(strikes=fine), tmp_path / "a", max_contracts=76)
    assert code == 0 and len(got) == 82
    code, said, got = second_day(flat(strikes=fine), tmp_path / "b", max_contracts=75)
    assert code == 2 and "76 new contracts are more than the limit of 75" in said
    # a position must not lose a day because of a wrong setting
    assert set(got["strike"]) == {95.0, 100.0, 105.0} and len(got) == 6 and "only those recorded before" in said
    assert (got["contracts_requested"] == 82).all() and "incomplete: 76 skipped because of a limit" in said


def test_above_the_total_limit_the_new_ones_closest_to_the_price_are_taken(tmp_path):
    fine = np.arange(90.0, 110.5, 0.5)
    fake = flat(price=102.1, strikes=fine)
    code, said, got = second_day(fake, tmp_path, strikes=(0.85, 1.15), max_total=20)
    assert code == 1 and "82 contracts are more than the total limit of 20" in said 
    assert "62 new ones are skipped" in said
    # 6 recorded before and 14 new: the 7 strikes nearest to 102.1 that are not among 95, 100, 105
    near = sorted((k for k in fine if k not in (95, 100, 105)), key=lambda k: abs(k - 102.1))[:7]
    assert sorted(set(got["strike"])) == sorted([95.0, 100.0, 105.0, *near]) and len(got) == 20
    assert (got["contracts_requested"] == 82).all() and "incomplete: 62 skipped" in said
    fake.stock_type = None
    fake.now += timedelta(minutes=5)
    said = run(fake, tmp_path, days=(8,), strikes=(0.85, 1.15), max_total=5)[1]  # two reasons, each with its own number
    assert "incomplete: 62 skipped because of a limit, 20 quote type of the underlying unknown" in said
    assert "Total: 20 contracts" in said


@pytest.mark.parametrize("total, taken, code", [(82, 82, 0), (81, 81, 1), (6, 6, 1), (3, 6, 1)])
def test_total_limit_never_costs_a_contract_recorded_before(tmp_path, total, taken, code):
    result, said, got = second_day(flat(strikes=np.arange(90.0, 110.5, 0.5)), tmp_path, max_total=total)
    assert (result, len(got)) == (code, taken) and {95.0, 100.0, 105.0} <= set(got["strike"])


def test_one_new_underlying_over_the_limit_does_not_stop_the_followed_ones(tmp_path):
    run(flat(), tmp_path, days=(9,), strikes=(0.94, 1.06))
    fake = flat(strikes=np.arange(90.0, 110.5, 0.5))
    real = storage.stored_contracts
    symbols = []

    def stored_contracts(underlying, *args):  # the second one has no history
        symbols.append(underlying)
        return real(underlying, *args) if len(symbols) == 1 else []

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(storage, "stored_contracts", stored_contracts)
        code, said = run(fake, tmp_path / "x", days=(9,), underlyings=(SPY, SPY), max_contracts=5)
    assert code == 2 and "Nothing was downloaded" in said  # nothing in this folder yet
    symbols.clear()
    fake.now = fake.start = NOON + timedelta(minutes=5)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(storage, "stored_contracts", stored_contracts)
        code, said = run(fake, tmp_path, days=(9,), underlyings=(SPY, SPY), max_contracts=5)
    assert code == 2 and said.count("more than the limit") == 2 and said.count("6 of 82 answered") == 1


def test_dry_run_tells_that_a_limit_is_exceeded():
    """Exit codes are those of the real run."""
    assert run(FakeIB(), dry_run=True, max_contracts=5)[0] == 2
    assert run(FakeIB(), dry_run=True, max_total=5)[0] == 1
    assert run(FakeIB(), dry_run=True)[0] == 0


def test_recorded_contracts_come_first(tmp_path):
    """If the connection is lost, the prices of possible positions should be there already."""
    run(flat(), tmp_path, days=(9,), strikes=(0.94, 1.06))
    before = storage.stored_contracts("SPY", "ibkr", date(2026, 12, 21), tmp_path)
    plan = make(flat(strikes=np.arange(90.0, 111.0))).plan(SPY, days=(2, 9), strikes=(0.9, 1.1), recorded=before)
    taken = [(d.contract.lastTradeDateOrContractMonth, d.contract.strike) for d in plan.contracts]
    assert len(taken) == 84 and set(taken[:6]) == {("20261230", k) for k in (95.0, 100.0, 105.0)}


def test_a_recorded_contract_that_vanished_is_named(tmp_path):
    code, said, got = second_day(flat(listed=(90.0, 100.0, 105.0, 110.0)), tmp_path)
    assert "2 contracts recorded before are no longer listed" in said and code == 1  # also for a scheduled task
    assert (got["contracts_unlisted"] == 2).all() and 95.0 not in set(got["strike"])


def test_no_answer_about_recorded_contracts_leaves_them_missing(tmp_path):
    fake = flat()
    fake.fails["20261230"] = TimeoutError()
    code, said, got = second_day(fake, tmp_path, days=(24,))
    assert code == 1 and "no answer about 6 contracts" in said and (got["contracts_requested"] == 16).all()


def test_a_damaged_file_does_not_stop_the_day(tmp_path):
    run(flat(), tmp_path, days=(9,))
    fake = flat()
    fake.now = fake.start = NOON + timedelta(minutes=5)
    run(fake, tmp_path, days=(9,))
    first, second = sorted(tmp_path.rglob("*.parquet"))
    first.write_bytes(b"")
    fake.now = fake.start = NOON + timedelta(days=1)
    code, said = run(fake, tmp_path, days=(8,), strikes=(0.99, 1.01))
    assert code == 0 and "WARNING SPY: skipped damaged files" in said and "10 of them recorded before, 0 new" in said
    for file in tmp_path.rglob("*.parquet"):
        file.write_bytes(b"")
    code, said = run(flat(), tmp_path)
    assert code == 1 and "not planned: damaged files" in said  # nobody knows what has to be followed


def test_dry_run_counts_recorded_contracts_if_it_can(tmp_path):
    code, said, got = second_day(flat(), tmp_path, dry_run=True)
    assert code == 0 and "6 of them recorded before, 4 new" in said and got.empty
    code, said, got = second_day(flat(), tmp_path / "b", dry_run=True, max_contracts=3)
    assert code == 2 and "Total: 6 contracts" in said and got.empty
    code, said = run(flat(), dry_run=True)
    assert code == 0 and "contracts recorded before are not counted: no data folder" in said


@pytest.mark.parametrize("lose", [lambda f: setattr(f, "up", False), lambda f: f.errorEvent.emit(-1, 1100, "", None)])
@pytest.mark.parametrize("moment", range(6))
def test_dry_run_with_a_lost_connection_never_ends_with_zero(lose, moment):
    """Lost at each of the requests in turn, also right after the last answer."""
    fake, count = FakeIB(), [0]
    names = ("reqContractDetails", "reqSecDefOptParams", "reqMktData", "sleep")

    def wrap(real):
        def request(*args, **kwargs):
            answer = real(*args, **kwargs)
            count[0] += 1
            if count[0] == moment + 1:
                lose(fake)
            return answer

        return request

    for name in names:
        setattr(fake, name, wrap(getattr(fake, name)))
    code, said = run(fake, dry_run=True)
    assert count[0] > moment and code == 1 and "ERROR" in said, said


def test_weeklies_settled_at_the_close_come_before_other_classes():
    fake = flat()
    index(fake, "SPX")
    fake.chains = [fake.chain("SPXO", exchange="CBOE"), fake.chain("SPXW", EXPIRIES[:3], "CBOE")]
    plan = make(fake).plan(SPX, days=(9, 60))
    assert list(plan.expiries.values()) == ["SPXW", "SPXO"]  # only SPXO has the second date


def test_a_followed_contract_keeps_its_class_and_its_side(tmp_path):
    """An SPXW call recorded once stays an SPXW call, though SPX has the same date and the put never came."""
    fake = flat(strikes=(100.0,))
    index(fake, "SPX")
    fake.chains = [fake.chain("SPXW", exchange="CBOE")]
    fake.changes[(100.0, "P")] = {"bid": np.nan, "ask": np.nan}
    run(fake, tmp_path, days=(25,), underlyings=(SPX,))
    fake = flat(price=200.0, strikes=(100.0, 200.0))
    fake.now = fake.start = NOON + timedelta(days=1)
    index(fake, "SPX")
    fake.chains = [fake.chain("SPXW", exchange="CBOE"), fake.chain("SPX", ["20270115"], "CBOE")]
    code, said = run(fake, tmp_path, days=(24,), underlyings=(SPX,))
    got = storage.read_chains("SPX", date(2026, 12, 22), root=tmp_path)
    assert code == 0 and "recorded before with 2027-01-15 SPXW" in said
    assert set(got[["trading_class", "strike", "right"]].itertuples(index=False, name=None)) == {
        ("SPXW", 100.0, "C"), ("SPX", 200.0, "C"), ("SPX", 200.0, "P")
    }  # fmt: skip


@pytest.mark.parametrize("pause", [1, 30, 80])
def test_history_has_no_age_limit(tmp_path, pause):
    """Recorded once, then only looked at after a day, a month or almost three months."""
    start = date(2027, 1, 5)
    ibkr.run(make(Market(start, 100.0, SPX)), [SPX], steps={"SPX": 5}, root=tmp_path, say=lambda _: None)
    first = contracts(storage.read_chains("SPX", root=tmp_path))
    later = start + timedelta(days=pause)
    ibkr.run(make(Market(later, 125.0, SPX)), [SPX], steps={"SPX": 5}, root=tmp_path, say=lambda _: None)
    alive = {c for c in first if c[0].date() >= later}
    assert alive and alive <= contracts(storage.read_chains("SPX", later, root=tmp_path))
    # on the day after its last trading day a contract is over, even if it expires only on that day
    last = min(c[0].date() for c in first)
    assert len(storage.stored_contracts("SPX", "ibkr", last, tmp_path)) > len(alive) - 1
    after = storage.stored_contracts("SPX", "ibkr", last + timedelta(days=1), tmp_path)
    assert after and min(c.last_trade_date for c in after) > last + timedelta(days=1)


def test_new_contracts_without_an_answer_count_for_the_limit():
    """They may exist, so nobody can say that the limit holds."""
    fake = flat()
    fake.fails["20270115"] = TimeoutError()
    assert run(fake, dry_run=True, max_contracts=20)[0] == 1
    assert run(fake, dry_run=True, max_contracts=19)[0] == 2


def test_a_capture_without_a_data_folder_does_not_start():
    fake = FakeIB()
    with pytest.raises(ValueError, match="no data folder"):
        run(fake)
    assert not fake.quoted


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
    assert code == 0 and "12 of 12 answered" in said and "no longer listed" not in said  # they never were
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
    assert code == 1 and "0 of 16 answered" in said and "nothing stored for SPY" in said
    assert not list(tmp_path.rglob("*.parquet"))


def test_too_many_contracts_stop_everything_before_the_start(tmp_path):
    fake = FakeIB(strikes=np.arange(90.0, 111.0))
    code, said = run(fake, tmp_path, max_contracts=20)
    count = int(re.search(r"ERROR SPY: (\d+) new contracts are more than the limit of 20", said)[1])
    assert code == 2 and count == 80 and "Nothing was downloaded" in said
    assert not fake.quoted and not list(tmp_path.rglob("*.parquet"))
    low, high = map(float, re.search(r"--strikes (\S+) (\S+) would fit", said).groups())
    code, said = run(FakeIB(strikes=np.arange(90.0, 111.0)), tmp_path, max_contracts=20, strikes=(low, high))
    assert code == 0 and ("20 of 20" in said or "18 of 18" in said)  # it really fits


@pytest.mark.parametrize("big", [0, 1, 2])
def test_the_limit_holds_for_every_underlying(tmp_path, big):
    """Whichever of them is too big, nothing starts."""
    desk = make(FakeIB())
    real, planned = desk.plan, []

    def plan(u, days, strikes, *more):
        planned.append(u)
        return real(u, days, strikes if len(planned) - 1 == big else (0.99, 1.01), *more)

    desk.plan = plan
    said = []
    code = ibkr.run(desk, [SPY] * 3, days=(9,), strikes=(0.8, 1.2), max_contracts=4, root=tmp_path, say=said.append)
    assert code == 2 and len(planned) == 3 and not desk.ib._ib.quoted and "Nothing was downloaded." in said
    assert sum("more than the limit" in line for line in said) == 1


def test_no_range_is_suggested_if_none_fits():
    said = run(flat(strikes=(100.0,)), max_contracts=1, dry_run=True)[1]
    assert "4 new contracts are more than the limit of 1" in said and "would fit" not in said


def test_limit_itself_is_allowed(tmp_path):
    assert run(FakeIB(), tmp_path, max_contracts=16)[0] == 0
    assert run(FakeIB(), tmp_path / "b", max_contracts=15)[0] == 2
    # contracts that do not exist cost nothing and do not count
    assert run(FakeIB(listed=(95.0, 100.0, 105.0)), tmp_path / "c", max_contracts=12)[0] == 0


def test_dry_run_requests_no_option_price(tmp_path):
    fake = FakeIB()
    code, said = run(fake, tmp_path, dry_run=True)
    assert code == 0 and not fake.quoted and not list(tmp_path.rglob("*")) and "NOTE" not in said
    assert "2026-12-30 (9d) SPY, 2027-01-15 (25d) SPY" in said and "16 contracts to download" in said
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
    assert "20 of 20 answered" in run(fake, tmp_path)[1]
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
    code, said = run(fake, tmp_path)
    assert code == 1 and "20 of 20 answered; 0 with bid and ask" in said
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
    assert code == 1 and re.search(r"SPY: \d+ of 20 answered", said) and "connection lost" in said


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


class SilentIB(FakeIB):
    """Leaves the first ``silent`` requests for the underlying's price without an answer, as TWS did."""

    def __init__(self, silent, **settings):
        super().__init__(**settings)
        self.silent, self.asked_at = silent, []

    def reqMktData(self, contract, ticks=""):
        ticker = super().reqMktData(contract, ticks)
        if contract.secType != "OPT":
            assert len(self.open) == 1  # the stream before was given back
            self.asked_at.append(self.now)
            self.stock_type, self.stock_quote = 1, {}
            if len(self.asked_at) <= self.silent:
                self.stock_type, self.stock_quote = None, {"last": np.nan}
        return ticker


@pytest.mark.parametrize("silent", range(ibkr.PRICE_TRIES + 2))
def test_a_request_without_a_price_is_repeated_a_few_times(tmp_path, silent):
    fake = SilentIB(silent)
    code, said = run(fake, tmp_path)
    waits = np.diff([t.timestamp() for t in fake.asked_at])
    assert np.allclose(waits, ibkr.PRICE_WAIT, atol=0.2)  # the full time before each new request
    if silent < ibkr.PRICE_TRIES:
        assert code == 0 and len(storage.read_chains("SPY", root=tmp_path)) > 0
        assert len(fake.asked_at) == silent + 1 and (f"needed {silent + 1} requests" in said) == (silent > 0)
    else:
        assert code == 1 and "ERROR SPY: not planned: no price arrived in 3 requests of 20 s" in said
        assert len(fake.asked_at) == ibkr.PRICE_TRIES and not fake.open and not fake.quoted
        assert (fake.now - NOON).total_seconds() == pytest.approx(ibkr.PRICE_TRIES * ibkr.PRICE_WAIT, abs=1)


def test_a_slow_price_needs_no_second_request(tmp_path):
    fake = SilentIB(0)
    real = fake.reqMktData

    def slow(contract, ticks=""):
        ticker = real(contract, ticks)
        if contract.secType != "OPT":
            fake.stock_quote = {"last": np.nan}
            fake.at = [(fake.now + timedelta(seconds=ibkr.PRICE_WAIT - 1), fake.stock_quote.clear)]
        return ticker

    fake.reqMktData = slow
    assert run(fake, tmp_path)[0] == 0 and len(fake.asked_at) == 1


def test_yesterdays_close_is_the_last_resort():
    """It says nothing about today, so a new request comes first."""
    fake = SilentIB(1)
    real = fake.reqMktData
    fake.reqMktData = lambda *a: setattr(ticker := real(*a), "close", 50.0) or ticker
    plan = make(fake).plan(SPY, days=(9,), strikes=(0.9, 1.1))
    assert plan.tries == 2 and plan.price == pytest.approx(100, abs=1)


def test_a_missing_price_is_explained_by_what_tws_said():
    fake = SilentIB(9)
    text = "Market data farm connection has become inactive"
    fake.at = [
        (NOON + timedelta(seconds=5), lambda: fake.errorEvent.emit(-1, 2104, "all fine", None)),
        (NOON + timedelta(seconds=6), lambda: fake.errorEvent.emit(-1, 2108, text, None)),
        (NOON + timedelta(seconds=30), lambda: fake.errorEvent.emit(4, 354, "Not subscribed, U1234567", None)),
        (NOON + timedelta(seconds=50), lambda: fake.errorEvent.emit(5, 354, "Not subscribed, U1234567", None)),
    ]
    said = run(fake, dry_run=True)[1]
    assert f"TWS said: 2108 {text}; 354 Not subscribed, <account>\n" in said  # each once, no account number
    assert "TWS said: nothing" in run(SilentIB(9), dry_run=True)[1]
    # what was said about one underlying is not blamed for the next
    fake = SilentIB(9)
    fake.at = [(NOON + timedelta(seconds=5), lambda: fake.errorEvent.emit(-1, 2108, text, None))]
    said = run(fake, dry_run=True, underlyings=(SPY, SPY))[1]
    assert said.count("TWS said: 2108") == 1 and said.count("TWS said: nothing") == 1


@pytest.mark.parametrize("second", [3, 30, 55])
def test_waiting_for_a_price_ends_with_the_connection(second):
    fake = SilentIB(9)
    fake.at = [(NOON + timedelta(seconds=second), lambda: lose_socket(fake))]
    code, said = run(fake, dry_run=True)
    assert code == 1 and "connection lost while waiting" in said
    assert (fake.now - NOON).total_seconds() < second + 0.5 and len(fake.asked_at) == second // 20 + 1


def test_a_silent_underlying_does_not_cost_the_others(tmp_path):
    """Its lines are free again for the options of the next one."""
    fake = SilentIB(ibkr.PRICE_TRIES)
    code, said = run(fake, tmp_path, underlyings=(SPY, SPY), lines=5)
    assert code == 1 and said.count("no price arrived") == 1
    assert len(storage.read_chains("SPY", root=tmp_path)) == 16 and fake.most_open == 5


def test_a_new_request_works_with_the_real_library(tmp_path, monkeypatch):
    wire = Wire(monkeypatch)
    real, stocks = wire.receive, []

    def receive(client, name, *args):
        real(client, name, *args)
        if name == "reqMktData" and args[1].secType == "STK":
            stocks.append(args[0])
            if len(stocks) == 1:
                wire.streams[args[0]] = Contract(secType="NONE")  # nothing will come for it

    wire.receive = receive
    quiet = wire.sleep

    def sleep(tws, seconds):
        held = {k: wire.streams.pop(k) for k in [k for k, c in wire.streams.items() if c.secType == "NONE"]}
        quiet(tws, seconds)
        wire.streams.update(held)

    wire.sleep = sleep
    code, said = wire.run(tmp_path)
    assert code == 0 and "needed 2 requests" in said and len(stocks) == 2
    got = storage.read_chains("SPY", root=tmp_path)
    assert len(got) == 20 and (got["quote_type"] == "delayed").all()
    assert not [c for c in wire.streams.values() if c.secType != "STK"]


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


# --- how much of the answer is a real quote

NO_QUOTE = {"bid": -1.0, "ask": -1.0}
CLOSED = "20261221:CLOSED"


def lacking(count, strikes=(96.0, 98.0, 100.0, 102.0, 104.0), values=NO_QUOTE):
    """A chain of 20 contracts near the money; the first ``count`` of 10 pairs of strike and right lack ``values``."""
    fake = flat(strikes=strikes)
    pairs = [(k, r) for k in strikes for r in "CP"]
    fake.changes = {pair: values for pair in pairs[:count]}
    return fake


def summary(said):
    return next(line for line in said.splitlines() if " answered" in line)


@pytest.mark.parametrize(
    "values, quoted, greeks",
    [
        ({}, 20, 20),
        (NO_QUOTE, 14, 20),
        ({"bid": -1.0}, 14, 20),
        ({"ask": np.nan}, 14, 20),
        ({"bid": 0.0}, 14, 20),  # nobody buys
        ({"ask": 0.0}, 14, 20),
        ({"modelGreeks": None}, 20, 14),
        ({"modelGreeks": OptionComputation(0, impliedVol=0.2)}, 20, 14),
        ({"modelGreeks": OptionComputation(0, delta=0.5, gamma=0.1, theta=-0.1, vega=0.1)}, 20, 14),
        ({**NO_QUOTE, "modelGreeks": None}, 14, 14),
    ],
)
def test_summary_counts_quotes_and_greeks(tmp_path, values, quoted, greeks):
    """Three of ten pairs of strike and right lack something, on two expiries."""
    said = run(lacking(3, values=values), tmp_path)[1]
    assert summary(said).startswith(
        f"SPY: 20 of 20 answered; {quoted} with bid and ask; {greeks} with IV and Greeks;"
    )


def test_summary_counts_what_is_stored(tmp_path):
    fake = lacking(4)
    fake.changes[(104.0, "P")] = {"modelGreeks": None}
    said = run(fake, tmp_path)[1]
    got = storage.read_chains("SPY", root=tmp_path)
    assert f"; {(got['bid'].notna() & got['ask'].notna()).sum()} with bid and ask;" in summary(said)
    assert f"; {got['iv'].notna().sum()} with IV and Greeks;" in summary(said)


def test_both_first_real_captures_are_told_apart(tmp_path):
    """24 December 2026, exchange closed: neither had a bid or ask, only SPX had IV and Greeks."""
    for greeks in (True, False):
        fake = lacking(10, values=NO_QUOTE if greeks else {**NO_QUOTE, "modelGreeks": None})
        fake.stock.liquidHours = CLOSED
        code, said = run(fake, tmp_path / str(greeks))
        assert code == 0 and f"20 of 20 answered; 0 with bid and ask; {20 * greeks} with IV" in said
        assert "NOTE 0 of 20" in said and "WARNING only" not in said
        assert ("WARNING no contract has IV" in said) != greeks


@pytest.mark.parametrize("missing, low", [(0, False), (2, False), (3, True), (10, True)])
@pytest.mark.parametrize("hours, is_open", [(HOURS, True), (CLOSED, False), ("", False)])
def test_few_quotes_are_a_fault_only_while_the_exchange_is_open(tmp_path, missing, low, hours, is_open):
    """Exactly 80% is enough."""
    fake = lacking(missing)
    fake.stock.liquidHours = hours
    code, said = run(fake, tmp_path)
    assert code == int(low and is_open)
    assert (f"WARNING only {20 - 2 * missing} of 20 contracts" in said) == (low and is_open)
    assert (f"NOTE {20 - 2 * missing} of 20 contracts" in said) == (low and not is_open)


@pytest.mark.parametrize("hours, is_open", [(HOURS, True), (CLOSED, False), ("", False)])
@pytest.mark.parametrize("missing", [9, 10])
def test_no_greeks_at_all_gives_its_own_warning(tmp_path, hours, is_open, missing):
    fake = lacking(missing, values={"modelGreeks": None})
    fake.stock.liquidHours = hours
    code, said = run(fake, tmp_path)
    assert ("WARNING no contract has IV and all four Greeks" in said) == (missing == 10)
    assert code == int(missing == 10 and is_open) and "have bid and ask" not in said


def test_far_contracts_without_a_bid_are_normal(tmp_path):
    """Strikes 5% away still count, those farther away do not, however many they are."""
    far = (70.0, 80.0, 90.0, 94.9, 105.1, 110.0, 120.0, 130.0)
    fake = flat(strikes=(95.0, 105.0, *far))
    fake.changes = {(k, r): {"bid": 0.0} for k in far for r in "CP"}
    code, said = run(fake, tmp_path, strikes=(0.7, 1.3), steps={"SPY": 0.1})
    assert code == 0 and "40 of 40 answered; 8 with bid and ask" in said and "have bid and ask" not in said
    fake.changes = {(k, r): {"bid": 0.0} for k in (95.0, 105.0) for r in "CP"}
    code, said = run(fake, tmp_path / "near", strikes=(0.7, 1.3), steps={"SPY": 0.1})
    assert code == 1 and "WARNING only 0 of 8 contracts" in said


def test_followed_contracts_do_not_cause_the_warning_after_a_jump(tmp_path):
    """The price jumps by 30%: what was near the money yesterday lost its bid and is still recorded."""
    old, new = (98.0, 100.0, 102.0), (127.4, 130.0, 132.6)
    first = flat(strikes=old)
    assert run(first, tmp_path, strikes=(0.98, 1.02), steps={"SPY": 0.1})[0] == 0
    fake = flat(price=130.0, strikes=old + new)
    fake.now = fake.start = NOON + timedelta(days=1)
    fake.changes = {(k, r): {"bid": 0.0} for k in old for r in "CP"}
    code, said = run(fake, tmp_path, days=(8, 24), strikes=(0.98, 1.02), steps={"SPY": 0.1})
    assert "12 of them recorded before, 12 new" in said and "24 of 24 answered; 12 with bid and ask" in said
    assert code == 0 and "have bid and ask" not in said


def test_contracts_about_to_expire_are_not_judged(tmp_path):
    """Two days before the end a strike 4% away may have no buyer; seven days before it still counts."""
    code, said = run(lacking(10), tmp_path, days=(2,))
    assert code == 0 and "NOTE bid and ask not checked" in said and "WARNING" not in said
    for days, judged in ((6, False), (7, True)):
        fake = lacking(10)
        expiry = f"{NOON + timedelta(days=days):%Y%m%d}"
        fake.chains = [fake.chain("SPY", [expiry])]
        code, said = run(fake, tmp_path / str(days), days=(days,))
        assert (code == 1) == ("WARNING only 0 of 10" in said) == judged


@pytest.mark.parametrize(
    "option_type, start, seconds, fault",
    [
        (1, "14:30", 0, True),  # the opening bell
        (3, "14:30", 0, False),  # delayed prices are from before it
        (3, "14:49", 0, False),
        (3, "14:50", 0, True),
        (4, "14:49", 0, False),
        (3, "14:49", 58, False),  # the first of them are
        (1, "20:59", 0, True),
        (1, "20:59", 58, False),  # ends after the closing bell
    ],
)
def test_prices_must_come_from_open_hours(tmp_path, option_type, start, seconds, fault):
    fake = lacking(10)
    fake.option_type = option_type
    hour, minute = map(int, start.split(":"))
    fake.now = fake.start = NOON.replace(hour=hour, minute=minute) + timedelta(seconds=seconds)
    code, said = run(fake, tmp_path, lines=4)
    assert code == int(fault) and ("WARNING only 0 of 20" in said) == fault and ("NOTE 0 of 20" in said) != fault


def test_nothing_stored_has_no_counts(tmp_path):
    fake = lacking(10, values={"bid": np.nan, "ask": np.nan})
    code, said = run(fake, tmp_path)
    assert code == 1 and "0 of 20 answered" in said and "with bid and ask" not in said and "no contract" not in said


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
    assert seen["days"] is None and seen["strikes"] == (0.85, 1.15) and seen["steps"] == {}
    assert (seen["max_contracts"], seen["max_total"], seen["dry_run"]) == (600, 1500, False)
    assert [u.symbol for u in seen["u"]] == ["SPY", "SPX"] and seen["root"] == tmp_path / "data"
    assert not fake.up  # disconnected
    cli.main(["capture", "SPY", "--days", "5", "--strikes", "0.95", "1.05", "--max-contracts", "9", "--dry-run"])
    assert (seen["days"], seen["strikes"], seen["max_contracts"], seen["dry_run"]) == ([5], (0.95, 1.05), 9, True)
    cli.main(["capture", "SPY", "--dry-run", "--data", str(tmp_path)])
    assert seen["root"] == str(tmp_path)  # it has the contracts recorded before
    cli.main(["capture", "SPY", "BRK B", "--step", "spy=2.5", "BRK B=10", "--max-total", "77", "--data", str(tmp_path)])
    assert seen["steps"] == {"SPY": 2.5, "BRK B": 10} and seen["max_total"] == 77 and seen["root"] == tmp_path
    cli.main(["capture", "SPY", "--lines", "50", "--rate", "7", "--port", "4002", "--host", "tws", "--client-id", "3"])
    assert seen["desk"].lines == 50 and seen["connect"] == ("tws", 4002, 3, 7)
    seen.clear()
    with ibkr.single_capture():
        assert cli.main(["capture", "SPY"]) == 1
    assert not seen and "another capture is still running" in capsys.readouterr().err  # not even connected
    for wrong in (
        ["--strikes", "1.1", "0.9"], ["--strikes", "1", "1"], ["--days", "-1"], ["--lines", "1"],
        ["--lines", "2", "QQQ"], ["SPY"], ["--step", "QQQ=5"], ["--step", "SPY=0"], ["--step", "SPY=-5"],
        ["--step", "SPY=inf"], ["--step", "SPY=nan"], ["--step", "SPY=x"], ["--step", "5"], ["--max-total", "0"],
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
