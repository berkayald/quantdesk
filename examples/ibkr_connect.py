"""Check that Python can talk to TWS / IB Gateway (paper account first).

pip install ib_async
Ports: TWS paper 7497, TWS live 7496, Gateway paper 4002, Gateway live 4001.
"""

import sys

from ib_async import IB, Stock

port = int(sys.argv[1]) if len(sys.argv) > 1 else 7497
ib = IB()
ib.connect("127.0.0.1", port, clientId=1, readonly=True)
print("Connected. Accounts:", ["***" + a[-2:] for a in ib.managedAccounts()])

for p in ib.positions():
    print(f"{p.contract.localSymbol:<25} {p.position:>8} @ {p.avgCost:.2f}")

ib.reqMarketDataType(3)  # 3 = delayed data, works without a subscription
nasa = Stock("NASA", "SMART", "USD")
ib.qualifyContracts(nasa)
[ticker] = ib.reqTickers(nasa)
print("NASA last/close:", ticker.last, ticker.close)
ib.disconnect()
