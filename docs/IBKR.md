# Recording option chains from Interactive Brokers

`quantdesk capture` reads quotes from a running Trader Workstation (TWS) or IB Gateway and stores them outside this
repository. It connects read-only and lets only five kinds of messages through to TWS, all of them about contracts and
market data. Every other message is blocked, orders and positions included.
The steps below are for Windows PowerShell.

## 1. Set up TWS (once)

1. Log in to TWS, best with a paper account.
2. Open *Global Configuration > API > Settings*.
3. Switch on *Enable ActiveX and Socket Clients*.
4. Leave *Read-Only API* switched on. TWS then refuses every order that comes through the API, whatever the program.
5. Note the *Socket port*: 7497 for a paper account, 7496 for a live one (IB Gateway: 4002 and 4001).

Source: [initial setup](https://interactivebrokers.github.io/tws-api/initial_setup.html).

## 2. Install (once)

```powershell
cd <folder of this repository>
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[data,dev,ibkr]"
pytest -q
```

If PowerShell refuses to run `Activate.ps1`, use `.venv\Scripts\activate.bat` in the classic command prompt.

## 3. Choose the data folder (once)

The folder must be outside any git repository. Blanks, commas, brackets and Turkish letters are fine, but keep the quotes.

```powershell
setx QUANTDESK_DATA_DIR "C:\Örnek, Klasör\4) Quant\data"
```

Close PowerShell and open it again, because `setx` works only for new windows. Then activate the environment again.

## 4. Look at the plan

Do this between 9:30 and 16:00 New York time. No option price is requested; the price of the underlying is, because
the strike range depends on it.

```powershell
quantdesk capture SPY --strikes 0.98 1.02 --dry-run
```

It shows the expiries, the number of contracts and the longest time the download can take. For a live account add
`--port 7496`.

Whatever you record is followed until it expires (see step 7). For experiments use a data folder of their own, such as
`--data "C:\quant-test"`.

## 5. First small capture

```powershell
quantdesk capture SPY --strikes 0.98 1.02
```

Compare a few contracts with the option chain in TWS:

```powershell
python -c "from quantdesk import storage; q = storage.read_chains('SPY'); print(q[['expiry','strike','right','bid','ask','quote_type','quote_delay','iv','underlying_last','quote_issues']].to_string())"
```

- `quote_type` must be `live` only if you have a real-time subscription for US options. Otherwise it is `delayed`.
- `bid` and `ask` should match TWS. A delayed price is 15 to 20 minutes old.
- An empty cell means that nothing came. It is not a zero.

The capture itself says how much of the answer can be used:

```
SPY: 48 of 48 answered; 48 with bid and ask; 48 with IV and Greeks; 0 min 9 s
```

- **answered:** TWS said something about the bid or the ask. "There is none" is an answer too, so this number alone does
  not mean that there are prices. With the exchange closed all 48 can answer without a single price.
- **with bid and ask:** both are above zero.
- **with IV and Greeks:** the implied volatility and all four Greeks have arrived.

Two things give a `WARNING`, and exit code 1 if the prices are from the hours in which the exchange is open:

- **Fewer than 80% of the contracts near the money have both bid and ask.** Only strikes within 5% of the price of today
  and with 7 days or more left are judged. Far from the money and in the last days a missing bid is normal, because
  nobody pays for an option that will expire worthless. That includes contracts recorded before which the market has
  left behind. Near the money market makers quote nearly everything, so far below 100% something is wrong; 80%
  leaves room for a few gaps. The 80%, 5% and 7 days are judgement, not measured; the first captures with the exchange
  open will show whether they fit. Outside the open hours, or if those are unknown, there is only a `NOTE`.
- **No contract has IV and Greeks.** This warning also comes while the exchange is closed, but then the exit code stays 0.

Delayed prices are up to 20 minutes old. So in the first 20 minutes after the opening they count as prices from before it.

## 6. Check the units of theta and vega

Interactive Brokers does not document the unit of theta. The last lines of a capture compare its Greeks with our own
Black-Scholes values:

| Result | Meaning |
|---|---|
| theta near 1, vega near 1 | per calendar day and per volatility point, as assumed |
| theta near 1.45 | per trading day |
| theta near 365 | per year |
| vega near 100 | per volatility of 1.00 |

Until this has been confirmed, every row says `unverified` in `greek_units`. The check needs at least three calls and
three puts near the money with 14 days or more left.

## 7. The daily capture

```powershell
quantdesk capture SPY SPX:IND:CBOE
```

What it records:

- **Expiries:** the next four standard monthly ones (third Friday, or the day before if it is a holiday). They are the same tomorrow, until one expires and the
  next one follows. The closest expiry to "30 days" would be another one every few days.
- **Strikes:** multiples of a fixed step within 85% to 115% of the price. The step is absolute, so the same strikes
  come back when the price moves.
- **Everything recorded before:** a contract that was stored once is recorded in every later capture up to its last
  trading day, also if its strike has left the range. A position can be priced on every day with a capture.
- **One class per expiry:** SPX and SPXW can share a date but settle at different times (SPX in the morning, SPXW at the
  close). SPX is taken where it has the expiry, otherwise SPXW. The plan names the class, and every row has it in
  `trading_class`.

SPX options stop trading on the day before their expiry. The plan shows last trading days, usually Thursdays; the
stored `expiry` is the Friday and `last_trade_date` the Thursday. Underlyings without third-Friday expiries, such as VIX, need `--days`.

| Option | Default | Meaning |
|---|---|---|
| `--strikes` | 0.85 1.15 | lowest and highest strike as a fraction of the price |
| `--step` | SPY=5 SPX=50 | distance between strikes; every listed strike for other underlyings. `--step QQQ=10 SPY=2` |
| `--days` | not used | take the expiry closest to each number of days instead of the monthly ones |
| `--max-contracts` | 600 | new contracts per underlying. If one underlying is above it, no new contract of any underlying is downloaded, only those recorded before; a fitting range is suggested; exit code 2 |
| `--max-total` | 1500 | all contracts per underlying. Above it those recorded before are downloaded and the new ones closest to the price; the number skipped is shown; exit code 1. Five underlyings at this limit can take up to 17 minutes, at 600 about 7 |
| `--lines` | 80 | market data lines in use at a time; the default allowance of 100 is shared with your TWS screens |
| `--rate` | 40 | requests per second; with 100 lines the allowance is 50 |

Limits: [market data lines](https://www.interactivebrokers.com/docs/market-data/market-data-lines),
[requests per second](https://www.interactivebrokers.com/docs/tws-api/doc/pacing-limitations/introduction).

## What the messages mean

| Message | Meaning |
|---|---|
| `480 of 600 answered`, `WARNING incomplete` | the chain is stored, with the numbers requested, not listed and received |
| `only 10 of 40 contracts ... have bid and ask` | too few prices near the money although the exchange was open (step 5); the chain is stored; exit code 1 |
| `bid and ask not checked` | no contract near the money with 7 days or more left, so nothing can be judged |
| `no contract has IV and all four Greeks` | TWS computed nothing; exit code 1 if the exchange was open |
| `not listed` | planned, but Interactive Brokers says there is no such contract; these are not missing |
| `quote type unknown` | nobody can say whether the price was live, so it was not stored |
| `no quote arrived` | no answer for bid or ask within 10 seconds |
| `the price needed 2 requests` | TWS left the first request for the price of the underlying unanswered; nothing is wrong |
| `no price arrived in 3 requests` | the underlying is left out; the message ends with what TWS said about it. Run the command again |
| `the exchange is closed` | prices can be old or missing |
| `skipped because of a limit` | contracts left out by `--max-contracts` or `--max-total` |
| `recorded before are no longer listed` | the terms of an option can change after a split or merger; look the contract up in TWS; exit code 1 until it would have expired |
| `another capture is still running` | only one capture at a time |

A lost connection ends the run; start it again and a new, complete chain is stored next to the incomplete one. The
command ends with exit code 0 only if every chain is complete and, with the exchange open, has bids, asks and Greeks. A dry run ends with 1 if the connection was lost.

## What it cannot do

- Bid and ask come without a time. `quote_time` is the moment the price reached us (`quote_time_basis` is `received`),
  and `quote_delay` says how far it was behind the market.
- `underlying_*` is the price of the underlying when the option's bid or ask last changed. If one of the two is live and
  the other delayed, the types differ and the implied volatility must not be recalculated from the pair.
- Implied volatility and Greeks come from Interactive Brokers' own model (`iv_basis` is `model`). They were calculated at
  another moment than the quote; `iv_underlying_price` is the price of the underlying used for them. To calculate a
  volatility from bid and ask, use `underlying_*` instead.
