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
quantdesk capture SPY --days 30 --strikes 0.98 1.02 --dry-run
```

It shows the expiries, the number of contracts and the longest time the download can take. For a live account add
`--port 7496`.

## 5. First small capture

```powershell
quantdesk capture SPY --days 30 --strikes 0.98 1.02
```

Compare a few contracts with the option chain in TWS:

```powershell
python -c "from quantdesk import storage; q = storage.read_chains('SPY'); print(q[['expiry','strike','right','bid','ask','quote_type','quote_delay','iv','underlying_last','quote_issues']].to_string())"
```

- `quote_type` must be `live` only if you have a real-time subscription for US options. Otherwise it is `delayed`.
- `bid` and `ask` should match TWS. A delayed price is 15 to 20 minutes old.
- An empty cell means that nothing came. It is not a zero.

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
quantdesk capture SPY QQQ SPX:IND:CBOE --strikes 0.97 1.03
```

| Option | Default | Meaning |
|---|---|---|
| `--days` | 7 14 30 45 60 90 | the expiry closest to each number of days |
| `--strikes` | 0.9 1.1 | lowest and highest strike as a fraction of the price |
| `--max-contracts` | 600 | per underlying; above it nothing is downloaded and a fitting range is suggested |
| `--lines` | 80 | market data lines in use at a time; the default allowance of 100 is shared with your TWS screens |
| `--rate` | 40 | requests per second; with 100 lines the allowance is 50 |

Limits: [market data lines](https://www.interactivebrokers.com/docs/market-data/market-data-lines),
[requests per second](https://www.interactivebrokers.com/docs/tws-api/doc/pacing-limitations/introduction).

## What the messages mean

| Message | Meaning |
|---|---|
| `480 of 600 contracts`, `WARNING incomplete` | the chain is stored, with the numbers requested, not listed and received |
| `not listed` | planned, but Interactive Brokers says there is no such contract; these are not missing |
| `quote type unknown` | nobody can say whether the price was live, so it was not stored |
| `no quote arrived` | no answer for bid or ask within 10 seconds |
| `the exchange is closed` | prices can be old or missing |
| `another capture is still running` | only one capture at a time |

A lost connection ends the run; start it again and a new, complete chain is stored next to the incomplete one. The
command ends with exit code 0 only if every chain is complete.

## What it cannot do

- Bid and ask come without a time. `quote_time` is the moment the price reached us (`quote_time_basis` is `received`),
  and `quote_delay` says how far it was behind the market.
- `underlying_*` is the price of the underlying when the option's bid or ask last changed. If one of the two is live and
  the other delayed, the types differ and the implied volatility must not be recalculated from the pair.
- Implied volatility and Greeks come from Interactive Brokers' own model (`iv_basis` is `model`). They were calculated at
  another moment than the quote; `iv_underlying_price` is the price of the underlying used for them. To calculate a
  volatility from bid and ask, use `underlying_*` instead.
