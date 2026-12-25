"""Record option chains from Interactive Brokers (TWS or IB Gateway).

This module reads market data and nothing else. Two guards see to that: ``ReadOnly`` offers our code a
short list of functions, and ``_restrict`` blocks every message to TWS that is not on ``MESSAGES``, also
those that ``ib_async`` would send by itself. No account data is asked for; TWS names the accounts of
the login when a program connects, and that is ignored.

Limits of the source, and how they are kept:

- 100 market data lines at a time by default, shared with the TWS screens
  (https://www.interactivebrokers.com/docs/market-data/market-data-lines): ``lines`` is 80.
- half as many requests per second as market data lines, so 50 by default
  (https://www.interactivebrokers.com/docs/tws-api/doc/pacing-limitations/introduction): ``rate`` is 40.
- bid and ask come without a time, only the last trade has one
  (https://interactivebrokers.github.io/tws-api/tick_types.html): times are stored as "received".
- the unit of theta is not documented: Greeks are stored as unverified, see ``unit_check``.

Which contracts are recorded: the next four standard monthly expiries, strikes on a fixed grid within a range
around the price, and every contract that was recorded before and still trades. So the price of a position
can be followed to its end, however far the market moves.
"""

from __future__ import annotations

import asyncio
import math
import os
import re
import tempfile
import warnings
from collections import Counter, deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import options, storage

MONTHS = 4  # standard monthly expiries recorded by default
STRIKES = (0.85, 1.15)  # fractions of the price of the underlying
STEPS = {"SPY": 5.0, "SPX": 50.0}  # distance between recorded strikes; others: every listed strike
MAX_CONTRACTS = 600  # contracts of one underlying that were not recorded before
MAX_TOTAL = 1500  # all contracts of one underlying
LINES = 80
RATE = 40

QUOTE_TYPES = {1: "live", 2: "frozen", 3: "delayed", 4: "delayed_frozen"}
OPEN_INTEREST = "101"  # generic tick; everything else needed comes by default
WAIT = 10.0  # seconds a contract gets to deliver everything
PRICE_WAIT = 20.0  # seconds to wait for the price of an underlying, longer because everything depends on it
PRICE_TRIES = 3  # its stream is requested this many times; the first request can stay without an answer
POLL = 0.1  # seconds between two looks at the open quotes
CONNECTION_LOST = {1100, 2110}  # TWS lost Interactive Brokers, although we still have TWS
ALL_WELL = {2104, 2106, 2158}  # "data farm connection is OK"
NO_SUCH_CONTRACT = 200
# When the exchange is open, fewer contracts with both bid and ask than this give a warning. Only contracts
# whose missing bid would be odd are counted: near the money and not about to expire. See docs/IBKR.md.
MIN_QUOTED = 0.8
NEAR_MONEY = 0.05  # largest distance of the strike from the price, as a fraction of the price
NEAR_DAYS = 7  # least number of calendar days to the last trading day
DELAY = timedelta(minutes=20)  # delayed prices are up to this old
# Set to True only after a real run has confirmed the units with ``unit_check``.
UNITS_VERIFIED = False

ALLOWED = frozenset(
    {
        "cancelMktData", "disconnect", "errorEvent", "isConnected", "reqContractDetails", "reqMarketDataType",
        "reqMktData", "reqSecDefOptParams", "sleep",
    }
)  # fmt: skip

# the only messages that may leave for TWS, apart from the start of the connection
MESSAGES = frozenset({"cancelMktData", "reqContractDetails", "reqMarketDataType", "reqMktData", "reqSecDefOptParams"})
_SENDING = re.compile("(calculate|cancel|exercise|place|query|replace|req|set|(un)?subscribe|update|verify)[A-Z]")
_LOCAL = {"setConnectOptions", "setOptionalCapabilities", "updateReqId"}  # these send nothing


class ReadOnly:
    """The part of ``ib_async.IB`` that this package may use. Anything else raises an error."""

    def __init__(self, ib):
        self._ib = ib

    def __getattr__(self, name: str):
        if name not in ALLOWED:
            raise PermissionError(f"quantdesk only reads market data; {name!r} is not allowed")
        return getattr(self._ib, name)


def _restrict(client) -> None:
    """Make every function of the client that sends a message raise an error, except ``MESSAGES``."""

    def refuse(name: str) -> Callable:
        def refused(*args, **kwargs):
            raise PermissionError(f"quantdesk only reads market data; the message {name!r} is not allowed")

        return refused

    for name in dir(client):
        if (_SENDING.match(name) or name == "requestFA") and name not in MESSAGES | _LOCAL:
            setattr(client, name, refuse(name))


async def _no_positions() -> list:
    return []


def connect(host: str = "127.0.0.1", port: int = 7497, client_id: int = 71, rate: int = RATE) -> ReadOnly:
    """Connect read-only to a running TWS or IB Gateway."""
    from ib_async import IB, StartupFetchNONE

    if client_id < 1:
        # for client 0 TWS would hand over the orders that were entered by hand
        raise ValueError(f"the client id must be 1 or higher, got {client_id}")
    ib = IB()
    _restrict(ib.client)
    ib.reqPositionsAsync = _no_positions  # ib_async 2.1 asks for positions whatever fetchFields says
    ib.client.MaxRequests = rate
    ib.RequestTimeout = 60
    ib.RaiseRequestErrors = True  # tells "no such contract" from "no answer"
    ib.connect(host, port, clientId=client_id, readonly=True, timeout=15, fetchFields=StartupFetchNONE)
    return ReadOnly(ib)


@contextmanager
def single_capture(path: Path | None = None) -> Iterator[None]:
    """Refuse a second capture at the same time. The system frees the lock even after a crash."""
    with open(path or Path(tempfile.gettempdir()) / "quantdesk-capture.lock", "a+") as f:
        f.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise RuntimeError("another capture is still running; wait until it has finished") from None
        yield


@dataclass(frozen=True)
class Underlying:
    symbol: str
    sec_type: str = "STK"
    exchange: str = "SMART"
    currency: str = "USD"

    @classmethod
    def parse(cls, text: str) -> Underlying:
        """``SPY`` is a US stock or fund; an index needs its exchange: ``SPX:IND:CBOE``."""
        parts = text.strip().upper().split(":")
        if len(parts) > 4 or not all(parts) or (len(parts) > 1 and parts[1] not in ("STK", "IND")):
            raise ValueError(f"expected SYMBOL or SYMBOL:STK|IND:EXCHANGE[:CURRENCY], got {text!r}")
        if len(parts) > 1 and parts[1] == "IND" and len(parts) < 3:
            raise ValueError(f"an index needs its exchange, such as SPX:IND:CBOE, got {text!r}")
        return cls(*parts)


@dataclass
class Plan:
    """What will be asked for one underlying. ``requested`` counts every planned contract."""

    underlying: Underlying
    details: object  # contract details of the underlying
    ticker: object  # its open price stream
    price: float
    expiries: dict[date, str]  # last trading day -> trading class
    step: float | None
    tries: int = 1  # requests until the price of the underlying arrived
    requested: int = 0
    unlisted: int = 0  # planned, but Interactive Brokers says there is no such contract
    recorded: list = field(default_factory=list)  # contract details of options that were recorded before
    new: list = field(default_factory=list)  # contract details of the others
    distances: list[float] = field(default_factory=list)  # |strike / price - 1| of new ones, answered or not
    delisted: int = 0  # recorded before, but there is no such contract any more
    skipped: int = 0  # left out because of a limit
    others: dict[date, set[str]] = field(default_factory=dict)  # expiries kept only for contracts recorded before

    @property
    def contracts(self) -> list:
        """What will be downloaded. Contracts recorded before come first, in case the connection is lost."""
        return self.recorded + self.new

    @property
    def to_download(self) -> int:
        """Contracts that exist, plus those for which no answer came."""
        return self.requested - self.unlisted

    @property
    def unanswered(self) -> int:
        return self.to_download - len(self.contracts) - self.skipped

    def keep_new(self, count: int) -> None:
        """Leave out all but the ``count`` new contracts with strikes closest to the price."""

        def distance(details) -> tuple:
            c = details.contract
            return abs(c.strike / self.price - 1), c.lastTradeDateOrContractMonth, c.strike, c.right

        kept = sorted(self.new, key=distance)[:count]
        self.skipped += len(self.new) - len(kept)
        self.new = kept

    def strikes_that_fit(self, limit: int) -> float | None:
        """The largest distance from the price that keeps the new contracts within ``limit``."""
        first_out = sorted(self.distances)[limit]
        width = math.floor(first_out * 1000 - 1e-6) / 1000
        return width if width > 0 else None


class Desk:
    """One connection with its settings. ``clock`` is replaced in tests."""

    def __init__(
        self, ib, *, lines: int = LINES, clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc)
    ):
        self.ib = ib
        self.lines = lines
        self.clock = clock
        self.lost = False  # stays True: streams do not always come back, so a new run is needed
        self.streams = 0  # open streams of underlyings, which use lines too
        self.messages: list[str] = []  # what TWS has said, to explain a missing price
        ib.errorEvent.connect(self._on_error)
        # live data where there is a subscription, otherwise delayed data; each quote says which one it is
        ib.reqMarketDataType(3)

    def _on_error(self, _request, code, text="", *_):
        if code in CONNECTION_LOST:
            self.lost = True
        if code not in ALL_WELL:
            # the output may be shared, so nothing that looks like an account number gets into it
            self.messages.append(f"{code} " + re.sub(r"\b[A-Z]{1,3}\d{5,}\b", "<account>", str(text)))

    @property
    def connected(self) -> bool:
        return not self.lost and self.ib.isConnected()

    def _stream(self, contract, ticks: str = ""):
        ticker = self.ib.reqMktData(contract, ticks)
        # ib_async 2.1 starts with 1 (live) here; only what TWS reports may count
        ticker.marketDataType = None
        return ticker

    def _wait(self, ready: Callable[[], bool], seconds: float = WAIT) -> bool:
        start = self.clock()
        while not ready():
            if not self.connected or (self.clock() - start).total_seconds() >= seconds:
                return False
            self.ib.sleep(POLL)
        return True

    def _open_underlying(self, contract) -> tuple[object, float, int]:
        """Open the price stream of an underlying: its ticker, its price and the number of requests needed.

        TWS can leave a request without any price although the next one is answered, so the stream is
        requested again a few times. Yesterday's close is used only if nothing else came until the end.
        """
        said = len(self.messages)
        for attempt in range(1, PRICE_TRIES + 1):
            ticker = self._stream(contract)
            arrived = self._wait(lambda t=ticker: _underlying_price(t) is not None, PRICE_WAIT)
            if arrived or attempt == PRICE_TRIES or not self.connected:
                break
            self.ib.cancelMktData(contract)
        price = _underlying_price(ticker) or _price(ticker.close)
        if price is not None:
            self.streams += 1
            return ticker, price, attempt
        if not self.connected:
            raise ConnectionError("connection lost while waiting for the price")
        self.ib.cancelMktData(contract)
        heard = "; ".join(dict.fromkeys(self.messages[said:])) or "nothing"
        raise ValueError(
            f"no price arrived in {PRICE_TRIES} requests of {PRICE_WAIT:g} s, so no strikes can be chosen. "
            f"TWS said: {heard}"
        )

    def _contract_details(self, contract) -> list:
        """What Interactive Brokers lists for a contract; an empty list means there is none."""
        from ib_async import RequestError

        try:
            return self.ib.reqContractDetails(contract)
        except RequestError as exc:
            if exc.code == NO_SUCH_CONTRACT:
                return []
            raise

    def plan(
        self,
        underlying: Underlying,
        days: Sequence[int] | None = None,
        strikes: tuple[float, float] = STRIKES,
        step: float | None = None,
        recorded: Iterable[storage.StoredContract] = (),
    ) -> Plan:
        """Choose contracts and look up which of them exist. Downloads no option price.

        Expiries: the next standard monthly ones, or the closest to each number of ``days``. Strikes: the
        multiples of ``step`` (None: every listed strike) within ``strikes``, which are fractions of the
        price of the underlying; the stream of that price stays open for ``capture``. Contracts in
        ``recorded`` are added up to their last trading day, whatever the price.
        """
        from ib_async import Contract, RequestError

        if not self.connected:
            raise ConnectionError("connection lost")
        u = underlying
        found = self._contract_details(
            Contract(secType=u.sec_type, symbol=u.symbol, exchange=u.exchange, currency=u.currency)
        )
        if len(found) != 1:
            raise ValueError(f"{u.symbol}: Interactive Brokers knows {len(found)} such contracts, expected one")
        details = found[0]
        chains = self.ib.reqSecDefOptParams(u.symbol, "", u.sec_type, details.contract.conId)
        exchange = "SMART" if any(c.exchange == "SMART" for c in chains) else u.exchange
        chains = [c for c in chains if c.exchange == exchange]
        # classes such as "2SPY" are options changed by a split or merger
        name = u.symbol.replace(" ", "").replace(".", "")
        chains = [c for c in chains if c.tradingClass.startswith(name)] or chains
        today = self.clock().astimezone(ZoneInfo(details.timeZoneId)).date()
        expiries = choose_expiries(chains, name, today, days)
        recorded = [c for c in recorded if c.last_trade_date >= today]
        if not expiries and not recorded:
            what = "options" if days is not None else "standard monthly expiries; choose others with --days"
            raise ValueError(f"{u.symbol}: Interactive Brokers lists no {what}")

        ticker, price, tries = self._open_underlying(details.contract)
        plan = Plan(u, details, ticker, price, expiries, step, tries)
        low, high = strikes[0] * price, strikes[1] * price

        def fits(strike: float) -> bool:
            if step is not None and abs(strike / step - round(strike / step)) > 1e-6:
                return False
            return low - 1e-6 <= strike <= high + 1e-6  # 1.15 * 100 is a little less than 115 for a computer

        # both by last trading day, trading class and multiplier: one lookup for each
        chosen: dict[tuple[date, str, int], set] = {}
        before: dict[tuple[date, str, int], set] = {}
        for chain in chains:
            for expiry in {_date(e) for e in chain.expirations}:
                if expiries.get(expiry) == chain.tradingClass:
                    group = chosen.setdefault((expiry, chain.tradingClass, int(float(chain.multiplier))), set())
                    group |= {(float(k), right) for k in chain.strikes if fits(k) for right in "CP"}
        for c in recorded:
            before.setdefault((c.last_trade_date, c.trading_class, c.multiplier), set()).add((c.strike, c.right))

        for key in sorted({*chosen, *before}):
            expiry, trading_class, multiplier = key
            known = before.get(key, set())
            planned = known | chosen.get(key, set())
            if key not in chosen:
                plan.others.setdefault(expiry, set()).add(trading_class)
            listed = None
            if self.connected:
                wanted = Contract(
                    secType="OPT", symbol=u.symbol, lastTradeDateOrContractMonth=f"{expiry:%Y%m%d}",
                    exchange=exchange, currency=u.currency, tradingClass=trading_class, multiplier=str(multiplier),
                )  # fmt: skip
                try:
                    found = self._contract_details(wanted)
                    listed = {(float(d.contract.strike), d.contract.right[:1]): d for d in found}
                except (RequestError, ConnectionError, TimeoutError, asyncio.TimeoutError):
                    pass  # no answer: the contracts stay requested and will be missing
            if listed is None:
                there = planned
            else:
                there = {k for k in listed if k in known or (key in chosen and fits(k[0]))}
                planned |= there
                plan.unlisted += len(planned - there)
                plan.delisted += len(known - there)
                plan.recorded += [listed[k] for k in sorted(there & known)]
                plan.new += [listed[k] for k in sorted(there - known)]
            plan.requested += len(planned)
            plan.distances += [abs(strike / price - 1) for strike, _ in there - known]
        if not plan.to_download:
            on_grid = "" if step is None else f" that are multiples of {step:g}"
            raise ValueError(f"{u.symbol}: no strikes between {low:g} and {high:g}{on_grid}")
        return plan

    def capture(self, plan: Plan, root: str | Path | None = None) -> Result:
        """Download the planned contracts and store what arrived.

        Every row holds the price of the underlying at the moment the option's own price arrived. A
        contract counts as received only with a known quote type and an answer for bid or ask; "no bid
        and no ask" is an answer too. Nothing is stored if the type of the underlying's price is unknown.
        """
        started = self.clock()
        problems = Counter({"skipped because of a limit": plan.skipped})
        rows = []
        if self._wait(lambda: _quote_type(plan.ticker) is not None):
            rows = self._download(plan, problems)
        elif self.connected:
            problems["quote type of the underlying unknown"] = plan.to_download - plan.skipped
        problems["connection lost or no answer"] = plan.to_download - len(rows) - sum(problems.values())
        path = quotes = None
        if rows:
            quotes = pd.DataFrame(rows)
            path = storage.write_chain(
                quotes,
                underlying=plan.underlying.symbol,
                captured_at=started.replace(microsecond=0),
                source="ibkr",
                exchange_tz=plan.details.timeZoneId,
                contracts_requested=plan.requested,
                contracts_unlisted=plan.unlisted,
                theta_unit="calendar_day",
                vega_unit="point",
                units_verified=UNITS_VERIFIED,
                root=root,
            )
        return Result(plan, path, quotes, +problems, (self.clock() - started).total_seconds())

    def _download(self, plan: Plan, problems: Counter[str]) -> list[dict]:
        waiting, open_quotes, rows = deque(plan.contracts), [], []
        lines = max(1, self.lines - self.streams)
        try:
            while (waiting or open_quotes) and self.connected:
                while waiting and len(open_quotes) < lines:
                    option = waiting.popleft()
                    ticker = self._stream(option.contract, OPEN_INTEREST)
                    open_quotes.append(_Quote(option, ticker, self.clock()))
                self.ib.sleep(POLL)
                for quote in list(open_quotes):
                    quote.look(plan.ticker)
                    if quote.complete or (self.clock() - quote.asked).total_seconds() >= WAIT:
                        open_quotes.remove(quote)
                        if problem := quote.problem:
                            problems[problem] += 1
                        else:
                            rows.append(quote.row())
                        self.ib.cancelMktData(quote.option.contract)
        except ConnectionError:
            pass
        # quotes still open when the connection was lost are left out: their last values never came
        return rows


@dataclass
class Result:
    plan: Plan
    path: Path | None  # None if nothing was stored
    quotes: pd.DataFrame | None
    problems: Counter[str]  # why contracts are missing
    seconds: float

    @property
    def received(self) -> int:
        return 0 if self.quotes is None else len(self.quotes)

    @property
    def complete(self) -> bool:
        return self.received == self.plan.to_download


class _Quote:
    """An open option quote. Keeps the underlying as it was when the option's price last changed."""

    def __init__(self, option, ticker, asked: datetime):
        self.option, self.ticker, self.asked = option, ticker, asked
        self.prices = (None, None, None, None)
        self.time = None
        self.underlying: dict = {}

    def look(self, underlying) -> None:
        t = self.ticker
        prices = tuple(None if _unset(x) else x for x in (t.bid, t.ask, t.bidSize, t.askSize))
        if prices != self.prices:
            self.prices, self.time = prices, t.time
            self.underlying = _underlying_fields(underlying)

    @property
    def problem(self) -> str | None:
        if self.prices[0] is None and self.prices[1] is None:
            return "no quote arrived"
        return "quote type unknown" if _quote_type(self.ticker) is None else None

    @property
    def _open_interest(self):
        return self.ticker.callOpenInterest if self.option.contract.right[:1] == "C" else self.ticker.putOpenInterest

    @property
    def complete(self) -> bool:
        greeks = self.ticker.modelGreeks
        return (
            self.problem is None
            and None not in self.prices[:2]
            and greeks is not None
            and greeks.impliedVol is not None
            and not _unset(self._open_interest)
        )

    def row(self) -> dict:
        c, t = self.option.contract, self.ticker
        bid, ask, bid_size, ask_size = self.prices
        g = t.modelGreeks
        values = {
            name: None if g is None else _number(getattr(g, source))
            for name, source in (
                ("iv", "impliedVol"), ("delta", "delta"), ("gamma", "gamma"), ("theta", "theta"), ("vega", "vega")
            )
        }  # fmt: skip
        return {
            **self.underlying,
            "expiry": _date(self.option.realExpirationDate or c.lastTradeDateOrContractMonth),
            "strike": float(c.strike),
            "right": c.right[:1],
            "multiplier": int(float(c.multiplier)),
            "trading_class": c.tradingClass,
            "currency": c.currency,
            "bid": _price(bid),
            "ask": _price(ask),
            "bid_size": _size(bid_size),
            "ask_size": _size(ask_size),
            "quote_type": _quote_type(t),
            "quote_time": self.time,
            "quote_time_basis": "received",
            **values,
            "iv_basis": None if all(v is None for v in values.values()) else "model",
            "iv_underlying_price": None if g is None else _price(g.undPrice),
            "open_interest": _size(self._open_interest),
            "volume": _size(t.volume),
            "contract_id": c.conId,
            "last_trade_date": _date(c.lastTradeDateOrContractMonth),
        }


def nearest_expiries(listed: set[date], today: date, days: Sequence[int]) -> list[date]:
    """For each number of calendar days the closest expiry, the earlier one if two are equally close."""
    coming = [e for e in listed if e >= today]
    return sorted({min(coming, key=lambda e: (abs((e - today).days - d), e)) for d in days}) if coming else []


def monthly_expiries(listed: Iterable[date], today: date) -> list[date]:
    """The standard monthly expiries from ``today`` on, as last trading days.

    Standard options expire on the third Friday, or on the Thursday before if that Friday is a holiday (as in
    June 2027). Options settled in the morning, such as those of the class SPX, stop trading one day earlier:
    on Thursday, or on Wednesday before such a holiday.
    """
    listed, found = set(listed), []
    for first in {e.replace(day=1) for e in listed}:
        friday = first + timedelta(days=(4 - first.weekday()) % 7 + 14)
        found += [d for d in (friday - timedelta(days=n) for n in range(3)) if d in listed][:1]
    return sorted(d for d in found if d >= today)


def choose_expiries(chains: Iterable, name: str, today: date, days: Sequence[int] | None = None) -> dict[date, str]:
    """Last trading days and the trading class recorded for each.

    An expiry has one class only: the one called ``name`` if it has that expiry, then that of the weeklies
    settled at the close (SPX before SPXW), then any other. Without
    ``days`` the next ``MONTHS`` standard monthly expiries of that class are taken.
    """
    chains = sorted(chains, key=lambda c: (c.tradingClass != name, c.tradingClass != name + "W", c.tradingClass))
    classes: dict[date, str] = {}
    for chain in chains:
        for expiry in chain.expirations:
            classes.setdefault(_date(expiry), chain.tradingClass)
    if days is not None:
        chosen = nearest_expiries(set(classes), today, days)
    else:
        chosen = monthly_expiries([e for e, c in classes.items() if c == chains[0].tradingClass], today)[:MONTHS]
    return {expiry: classes[expiry] for expiry in chosen}


def _date(text: str) -> date:
    return datetime.strptime(text[:8], "%Y%m%d").date()


def _unset(value) -> bool:
    """True if nothing has arrived for a field (None or NaN, depending on the ib_async version)."""
    return value is None or value != value


def _number(value) -> float | None:
    # very large numbers are Interactive Brokers' mark for "not computed"
    return None if _unset(value) or abs(value) > 1e300 else float(value)


def _price(value) -> float | None:
    """A price, or None. Interactive Brokers sends -1 where there is no quote."""
    value = _number(value)
    return None if value == -1 else value


def _size(value) -> int | None:
    value = _number(value)
    return None if value is None or value < 0 else round(value)


def _quote_type(ticker) -> str | None:
    return QUOTE_TYPES.get(ticker.marketDataType)


def _underlying_price(ticker) -> float | None:
    """The last price, or else the middle of bid and ask."""
    last, bid, ask = _price(ticker.last), _price(ticker.bid), _price(ticker.ask)
    if last:
        return last
    return (bid + ask) / 2 if bid and ask else None


def _underlying_fields(ticker) -> dict:
    bid, ask, last = _price(ticker.bid), _price(ticker.ask), _price(ticker.last)
    known = any(p is not None for p in (bid, ask, last))
    return {
        "underlying_bid": bid,
        "underlying_ask": ask,
        "underlying_last": last,
        "underlying_quote_type": _quote_type(ticker),
        "underlying_quote_time": ticker.time if known else None,
        "underlying_quote_time_basis": "received" if known else None,
    }


def is_open(details, now: datetime) -> bool | None:
    """Whether ``now`` is within the regular trading hours; None if the hours are unknown."""
    if not details.liquidHours or not details.timeZoneId:
        return None
    try:
        return any(s.start <= now < s.end for s in details.liquidSessions())
    except (ValueError, KeyError):
        return None


def with_bid_and_ask(quotes: pd.DataFrame) -> pd.Series:
    """Which contracts have a buyer and a seller. A price of 0 means that there is none."""
    return (quotes["bid"].astype(float) > 0) & (quotes["ask"].astype(float) > 0)


def with_greeks(quotes: pd.DataFrame) -> pd.Series:
    """Which contracts have an implied volatility and all four Greeks."""
    return quotes[["iv", "delta", "gamma", "theta", "vega"]].notna().all(axis=1)


def should_be_quoted(quotes: pd.DataFrame, price: float, day: date) -> pd.Series:
    """Which contracts normally have bid and ask while the exchange is open.

    Judged by the price of today, so contracts recorded before that the market has left behind do not count.
    """
    near = (quotes["strike"].astype(float) / price - 1).abs() <= NEAR_MONEY + 1e-9
    return near & (pd.to_datetime(quotes["last_trade_date"]) >= pd.Timestamp(day + timedelta(days=NEAR_DAYS)))


def quotes_from_open_hours(details, quotes: pd.DataFrame, start: datetime, end: datetime) -> bool:
    """Whether the exchange was surely open when these prices were made, delayed ones up to ``DELAY`` earlier."""
    delayed = quotes["quote_type"].str.startswith("delayed").any()
    return is_open(details, start - DELAY if delayed else start) is True and is_open(details, end) is True


def unit_check(quotes: pd.DataFrame, session_date: date, rate: float = 0.0375) -> dict[str, float] | None:
    """The source's theta and vega divided by our own Black-Scholes values for the same volatility.

    About 1 means per calendar day and per volatility point. Theta near 1.45 would mean per trading day,
    near 365 per year; vega near 100 per volatility of 1.00. Only options near the money with at least
    14 days left are used. Calls and puts are averaged, because interest and dividends move their
    thetas in opposite directions. None if there are too few such options.
    """
    q = quotes.astype({c: float for c in ("iv", "delta", "theta", "vega", "underlying_last")})
    q["days"] = [(e - session_date).days for e in q["expiry"]]
    spot = q["underlying_last"].fillna((q["underlying_bid"].astype(float) + q["underlying_ask"].astype(float)) / 2)
    q = q.assign(spot=spot)[q["delta"].abs().between(0.35, 0.65) & (q["days"] >= 14) & (q["iv"] > 0) & (spot > 0)]
    q = q.dropna(subset=["theta", "vega"])
    ratios: dict[str, list[float]] = {"theta": [], "vega": []}
    for right, kind in (("C", "call"), ("P", "put")):
        side = q[q["right"] == right]
        if len(side) < 3:
            return None
        own = [
            options.greeks(r.spot, r.strike, r.days / 365, rate, r.iv, kind) for r in side.itertuples(index=False)
        ]
        for name in ratios:
            ratios[name].append(float(np.median(side[name].to_numpy() / np.array([g[name] for g in own]))))
    return {name: sum(values) / 2 for name, values in ratios.items()}


def _recorded_before(underlying: str, root: str | Path | None, now: datetime, say: Callable[[str], None]) -> list:
    """Contracts recorded before that may still trade. A damaged file is named; the others still count."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # a day of margin, because the date at the exchange is not known yet
        found = storage.stored_contracts(underlying, "ibkr", now.date() - timedelta(days=1), root)
    for warning in caught:
        say(f"WARNING {underlying}: {warning.message}")
    return found


def _check_contents(plan: Plan, quotes: pd.DataFrame, start: datetime, end: datetime, say: Callable) -> bool:
    """Say if bids and asks or Greeks are missing. True if that is a fault, as the exchange was open."""
    was_open = quotes_from_open_hours(plan.details, quotes, start, end)
    day = start.astimezone(ZoneInfo(plan.details.timeZoneId)).date()
    judged = with_bid_and_ask(quotes)[should_be_quoted(quotes, plan.price, day)]
    which = f"within {NEAR_MONEY:.0%} of the price and with {NEAR_DAYS} days or more left"
    few = len(judged) > 0 and judged.mean() < MIN_QUOTED
    if not len(judged):
        say(f"  NOTE bid and ask not checked: no contract is {which}")
    elif few and was_open:
        say(f"  WARNING only {judged.sum()} of {len(judged)} contracts {which} have bid and ask")
    elif few:
        say(f"  NOTE {judged.sum()} of {len(judged)} contracts {which} have bid and ask; the prices were not")
        say("  surely made while the exchange was open, so this can be normal")
    no_greeks = not with_greeks(quotes).any()
    if no_greeks:
        say("  WARNING no contract has IV and all four Greeks")
    return was_open and (few or no_greeks)


def run(
    desk: Desk,
    underlyings: Sequence[Underlying],
    *,
    days: Sequence[int] | None = None,
    strikes: tuple[float, float] = STRIKES,
    steps: Mapping[str, float] | None = None,
    max_contracts: int = MAX_CONTRACTS,
    max_total: int = MAX_TOTAL,
    dry_run: bool = False,
    root: str | Path | None = None,
    say: Callable[[str], None] = print,
) -> int:
    """Plan all underlyings, then download them.

    ``steps`` replaces or extends ``STEPS``. If an underlying has more than ``max_contracts`` new contracts,
    no new contract is downloaded at all, only those recorded before. If all its contracts are more than
    ``max_total``, those recorded before are downloaded and the new ones closest to the price, as many as fit.

    Returns 0 if everything is complete, 1 if anything is missing, also bids and asks or Greeks while the
    exchange was open, 2 if ``max_contracts`` was exceeded.
    """
    from ib_async import RequestError

    began = desk.clock()
    steps = {**STEPS, **(steps or {})}
    plans, failed = [], False
    for u in underlyings:
        try:
            recorded = _recorded_before(u.symbol, root, began, say)
        except ValueError as exc:
            if not dry_run:
                raise
            say(f"NOTE contracts recorded before are not counted: {exc}")
            recorded = []
        except OSError as exc:  # without them, contracts would silently drop out
            say(f"ERROR {u.symbol}: not planned: {exc}")
            failed = True
            continue
        step = steps.get(u.symbol)
        try:
            plan = desk.plan(u, days, strikes, step, recorded)
        except (ValueError, RequestError, ConnectionError, TimeoutError, asyncio.TimeoutError) as exc:
            say(f"ERROR {u.symbol}: not planned: {exc or 'no answer'}")
            failed = True
            continue
        plans.append(plan)
        today = desk.clock().astimezone(ZoneInfo(plan.details.timeZoneId)).date()
        dates = ", ".join(f"{e} ({(e - today).days}d) {name}" for e, name in plan.expiries.items())
        say(f"{u.symbol}: price {plan.price:g}, last trading days and classes: {dates or 'none'}")
        if plan.tries > 1:
            say(f"  NOTE the price needed {plan.tries} requests")
        if days is None and len(plan.expiries) < MONTHS:
            say(f"  NOTE only {len(plan.expiries)} standard monthly expiries are listed")
        months = [12 * e.year + e.month for e in plan.expiries]
        if days is None and months and months[-1] - months[0] >= len(months):
            say("  NOTE no standard expiry is listed for a month in between; normal for many single stocks")
        if plan.others:
            also = ", ".join(f"{e} {'/'.join(sorted(names))}" for e, names in sorted(plan.others.items()))
            say(f"  and contracts recorded before with {also}")
        grid = "every listed strike" if step is None else f"every strike that is a multiple of {step:g}"
        say(f"  {grid} from {strikes[0] * plan.price:g} to {strikes[1] * plan.price:g}")
        say(f"  {plan.to_download} contracts to download, {plan.requested} planned, {plan.unlisted} not listed")
        say(f"  {len(plan.recorded)} of them recorded before, {len(plan.distances)} new")
        if plan.delisted:
            say(f"  WARNING {plan.delisted} contracts recorded before are no longer listed, perhaps after a split")
            failed = True
        if plan.unanswered:
            say(f"  WARNING no answer about {plan.unanswered} contracts; they will be missing")
            failed = True
        state = is_open(plan.details, desk.clock())
        if state is not True:
            what = "is closed" if state is False else "may be closed (trading hours unknown)"
            say(f"  WARNING the exchange {what}: prices can be old or missing")

    over = [p for p in plans if len(p.distances) > max_contracts]
    for p in over:
        say(f"ERROR {p.underlying.symbol}: {len(p.distances)} new contracts are more than the limit of {max_contracts}")
        if width := p.strikes_that_fit(max_contracts):
            say(f"  --strikes {1 - width:.3f} {1 + width:.3f} would fit; or a larger --step or --max-contracts")
    if over:
        for p in plans:
            p.keep_new(0)
        plans = [p for p in plans if p.contracts]
        if not plans:
            say("Nothing was downloaded.")
            return 2
        say("No new contract is downloaded, only those recorded before.")
    for p in plans:
        if (count := len(p.contracts)) > max_total:
            p.keep_new(max(0, max_total - len(p.recorded)))
            say(f"WARNING {p.underlying.symbol}: {count} contracts are more than the total limit of {max_total}")
            say(f"  {p.skipped} new ones are skipped, those farthest from the price; {len(p.contracts)} remain")
            failed = True

    lines = max(1, desk.lines - desk.streams)
    total = sum(len(p.contracts) for p in plans)
    say(f"Total: {total} contracts, at most about {_minutes(total * WAIT / lines)} of downloading")
    if dry_run:
        if not desk.connected:
            say("ERROR connection lost")
            failed = True
        say("Dry run: no option price was requested and nothing was stored.")
        return 2 if over else int(failed)

    for plan in plans:
        name, start = plan.underlying.symbol, desk.clock()
        try:
            result = desk.capture(plan, root)
        except (ValueError, OSError) as exc:  # one chain that cannot be stored must not cost the others
            say(f"ERROR {name}: nothing stored: {exc}")
            failed = True
            continue
        failed |= not result.complete
        answered = f"{name}: {result.received} of {plan.to_download} answered"
        if result.quotes is not None:
            answered += f"; {with_bid_and_ask(result.quotes).sum()} with bid and ask"
            answered += f"; {with_greeks(result.quotes).sum()} with IV and Greeks"
        say(f"{answered}; {_minutes(result.seconds)}")
        if result.path is None:
            say(f"  ERROR nothing stored for {name}")
        else:
            types = Counter(result.quotes["quote_type"])
            say(f"  {', '.join(f'{n} {t}' for t, n in types.items())}; {result.path}")
        if not result.complete:
            reasons = ", ".join(f"{n} {why}" for why, n in result.problems.items())
            say(f"  WARNING incomplete: {reasons}")
        if result.quotes is not None:
            failed |= _check_contents(plan, result.quotes, start, desk.clock(), say)
        if result.quotes is not None and not UNITS_VERIFIED:
            day = desk.clock().astimezone(ZoneInfo(plan.details.timeZoneId)).date()
            ratio = unit_check(result.quotes, day)
            say(
                "  units not checked: too few options near the money"
                if ratio is None
                else f"  units against our own Black-Scholes: theta {ratio['theta']:.2f}, vega {ratio['vega']:.2f}"
                " (both should be near 1)"
            )
    say(f"Finished in {_minutes((desk.clock() - began).total_seconds())}")
    return 2 if over else int(failed)


def _minutes(seconds: float) -> str:
    return f"{int(seconds) // 60} min {int(seconds) % 60} s"


def parse_strikes(low: float, high: float) -> tuple[float, float]:
    if not 0 < low < high < 10:
        raise ValueError(f"strikes are fractions of the price, low before high, such as 0.9 1.1; got {low:g} {high:g}")
    return low, high


def parse_step(text: str) -> tuple[str, float]:
    """``SPY=5``: record the strikes of SPY that are multiples of 5."""
    symbol, _, number = text.rpartition("=")
    try:
        step = float(number)
    except ValueError:
        step = 0.0
    if not symbol.strip() or not 0 < step < math.inf:
        raise ValueError(f"expected SYMBOL=STEP, such as SPY=5, got {text!r}")
    return symbol.strip().upper(), step
