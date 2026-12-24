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
"""

from __future__ import annotations

import asyncio
import math
import os
import re
import tempfile
from collections import Counter, deque
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import options, storage

DAYS = (7, 14, 30, 45, 60, 90)
STRIKES = (0.9, 1.1)
MAX_CONTRACTS = 600
LINES = 80
RATE = 40

QUOTE_TYPES = {1: "live", 2: "frozen", 3: "delayed", 4: "delayed_frozen"}
OPEN_INTEREST = "101"  # generic tick; everything else needed comes by default
WAIT = 10.0  # seconds a contract gets to deliver everything
POLL = 0.1  # seconds between two looks at the open quotes
CONNECTION_LOST = {1100, 2110}  # TWS lost Interactive Brokers, although we still have TWS
NO_SUCH_CONTRACT = 200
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
    expiries: list[date]
    requested: int = 0
    unlisted: int = 0  # planned, but Interactive Brokers says there is no such contract
    contracts: list = field(default_factory=list)  # contract details of the listed options
    distances: list[float] = field(default_factory=list)  # |strike / price - 1| of every contract to download

    @property
    def to_download(self) -> int:
        """Contracts that exist, plus those for which no answer came."""
        return self.requested - self.unlisted

    def strikes_that_fit(self, limit: int) -> float | None:
        """The largest distance from the price that keeps the plan within ``limit`` contracts."""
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
        ib.errorEvent.connect(self._on_error)
        # live data where there is a subscription, otherwise delayed data; each quote says which one it is
        ib.reqMarketDataType(3)

    def _on_error(self, _request, code, *_):
        if code in CONNECTION_LOST:
            self.lost = True

    @property
    def connected(self) -> bool:
        return not self.lost and self.ib.isConnected()

    def _stream(self, contract, ticks: str = ""):
        ticker = self.ib.reqMktData(contract, ticks)
        # ib_async 2.1 starts with 1 (live) here; only what TWS reports may count
        ticker.marketDataType = None
        return ticker

    def _wait(self, ready: Callable[[], bool]) -> bool:
        start = self.clock()
        while not ready():
            if not self.connected or (self.clock() - start).total_seconds() >= WAIT:
                return False
            self.ib.sleep(POLL)
        return True

    def _contract_details(self, contract) -> list:
        """What Interactive Brokers lists for a contract; an empty list means there is none."""
        from ib_async import RequestError

        try:
            return self.ib.reqContractDetails(contract)
        except RequestError as exc:
            if exc.code == NO_SUCH_CONTRACT:
                return []
            raise

    def plan(self, underlying: Underlying, days: Sequence[int] = DAYS, strikes: tuple[float, float] = STRIKES) -> Plan:
        """Choose expiries and strikes and look up which contracts exist. Downloads no option price.

        For each number of ``days`` the closest expiry is taken. The price of the underlying is needed
        because ``strikes`` are fractions of it; its stream stays open for ``capture``.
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
        own = [c for c in chains if c.tradingClass.startswith(u.symbol.replace(" ", "").replace(".", ""))]
        chains = own or chains
        today = self.clock().astimezone(ZoneInfo(details.timeZoneId)).date()
        expiries = nearest_expiries({_date(e) for c in chains for e in c.expirations}, today, days)
        if not expiries:
            raise ValueError(f"{u.symbol}: Interactive Brokers lists no options")

        ticker = self._stream(details.contract)
        self.streams += 1
        self._wait(lambda: _underlying_price(ticker) is not None)
        price = _underlying_price(ticker) or _price(ticker.close)
        if price is None:
            raise ValueError(f"{u.symbol}: no price arrived, so no strikes can be chosen")

        plan = Plan(u, details, ticker, price, expiries)
        low, high = strikes[0] * price, strikes[1] * price
        for expiry in expiries:
            for chain in chains:
                if expiry not in {_date(e) for e in chain.expirations}:
                    continue
                planned = {(float(k), right) for k in chain.strikes if low <= k <= high for right in "CP"}
                listed = None
                if self.connected:
                    wanted = Contract(
                        secType="OPT", symbol=u.symbol, lastTradeDateOrContractMonth=f"{expiry:%Y%m%d}",
                        exchange=exchange, currency=u.currency, tradingClass=chain.tradingClass,
                        multiplier=chain.multiplier,
                    )  # fmt: skip
                    try:
                        listed = {
                            (float(d.contract.strike), d.contract.right[:1]): d
                            for d in self._contract_details(wanted)
                            if low <= d.contract.strike <= high
                        }
                    except (RequestError, ConnectionError, TimeoutError, asyncio.TimeoutError):
                        pass  # no answer: the contracts stay requested and will be missing
                if listed is not None:
                    planned |= set(listed)
                    plan.unlisted += len(planned - set(listed))
                    plan.contracts += [listed[key] for key in sorted(listed)]
                plan.requested += len(planned)
                there = planned if listed is None else listed
                plan.distances += [abs(strike / price - 1) for strike, _ in there]
        if not plan.to_download:
            raise ValueError(f"{u.symbol}: no strikes between {low:g} and {high:g}")
        return plan

    def capture(self, plan: Plan, root: str | Path | None = None) -> Result:
        """Download the planned contracts and store what arrived.

        Every row holds the price of the underlying at the moment the option's own price arrived. A
        contract counts as received only with a known quote type and an answer for bid or ask; "no bid
        and no ask" is an answer too. Nothing is stored if the type of the underlying's price is unknown.
        """
        started = self.clock()
        problems: Counter[str] = Counter()
        rows = []
        if self._wait(lambda: _quote_type(plan.ticker) is not None):
            rows = self._download(plan, problems)
        elif self.connected:
            problems["quote type of the underlying unknown"] = plan.to_download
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


def run(
    desk: Desk,
    underlyings: Sequence[Underlying],
    *,
    days: Sequence[int] = DAYS,
    strikes: tuple[float, float] = STRIKES,
    max_contracts: int = MAX_CONTRACTS,
    dry_run: bool = False,
    root: str | Path | None = None,
    say: Callable[[str], None] = print,
) -> int:
    """Plan all underlyings, then download them. Returns 0 if everything is complete, 1 if anything is
    missing, 2 if a plan is over ``max_contracts``, in which case nothing is downloaded."""
    from ib_async import RequestError

    began = desk.clock()
    plans, failed = [], False
    for u in underlyings:
        try:
            plan = desk.plan(u, days, strikes)
        except (ValueError, RequestError, ConnectionError, TimeoutError, asyncio.TimeoutError) as exc:
            say(f"ERROR {u.symbol}: not planned: {exc or 'no answer'}")
            failed = True
            continue
        plans.append(plan)
        today = desk.clock().astimezone(ZoneInfo(plan.details.timeZoneId)).date()
        dates = ", ".join(f"{e} ({(e - today).days}d)" for e in plan.expiries)
        say(f"{u.symbol}: price {plan.price:g}, expiries {dates}")
        say(f"  {plan.to_download} contracts to download, {plan.requested} planned, {plan.unlisted} not listed")
        if (unanswered := plan.to_download - len(plan.contracts)) > 0:
            say(f"  WARNING no answer about {unanswered} contracts; they will be missing")
            failed = True
        state = is_open(plan.details, desk.clock())
        if state is not True:
            what = "is closed" if state is False else "may be closed (trading hours unknown)"
            say(f"  WARNING the exchange {what}: prices can be old or missing")

    total = sum(p.to_download for p in plans)
    lines = max(1, desk.lines - desk.streams)
    say(f"Total: {total} contracts, at most about {_minutes(total * WAIT / lines)} of downloading")
    over = [p for p in plans if p.to_download > max_contracts]
    for p in over:
        say(f"ERROR {p.underlying.symbol}: {p.to_download} contracts are more than the limit of {max_contracts}")
        if width := p.strikes_that_fit(max_contracts):
            say(f"  --strikes {1 - width:.3f} {1 + width:.3f} would fit; or fewer --days or a higher --max-contracts")
    if over:
        say("Nothing was downloaded.")
        return 2
    if dry_run:
        say("Dry run: no option price was requested and nothing was stored.")
        return int(failed)

    for plan in plans:
        name = plan.underlying.symbol
        try:
            result = desk.capture(plan, root)
        except (ValueError, OSError) as exc:  # one chain that cannot be stored must not cost the others
            say(f"ERROR {name}: nothing stored: {exc}")
            failed = True
            continue
        failed |= not result.complete
        say(f"{name}: {result.received} of {plan.to_download} contracts in {_minutes(result.seconds)}")
        if result.path is None:
            say(f"  ERROR nothing stored for {name}")
        else:
            types = Counter(result.quotes["quote_type"])
            say(f"  {', '.join(f'{n} {t}' for t, n in types.items())}; {result.path}")
        if not result.complete:
            reasons = ", ".join(f"{n} {why}" for why, n in result.problems.items())
            say(f"  WARNING incomplete: {reasons}")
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
    return int(failed)


def _minutes(seconds: float) -> str:
    return f"{int(seconds) // 60} min {int(seconds) % 60} s"


def parse_strikes(low: float, high: float) -> tuple[float, float]:
    if not 0 < low < high < 10:
        raise ValueError(f"strikes are fractions of the price, low before high, such as 0.9 1.1; got {low:g} {high:g}")
    return low, high
