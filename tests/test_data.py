import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from quantdesk import data

HEADER = "Date,Open,High,Low,Close,Volume\n"


def write(tmp_path, text):
    path = tmp_path / "p.csv"
    path.write_text(text)
    return path


def test_csv_is_sorted_and_cleaned(tmp_path):
    """Newest first, one date twice (the later line counts) and one day without a close."""
    rows = "2024-01-04,4,4,4,4,40\n2024-01-03,3,3,3,,30\n2024-01-02,1,1,1,1,10\n2024-01-02,2,5,1,3,20\n"
    df = data.load_prices(csv=write(tmp_path, HEADER + rows))
    assert list(df.index) == [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-04")]
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert df.iloc[0].to_list() == [2, 5, 1, 3, 20]


def test_bad_csv_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="volume"):
        data.load_csv(write(tmp_path, "date,open,high,low,close\n2024-01-02,1,1,1,1\n"))
    with pytest.raises(ValueError, match="date"):
        data.load_csv(write(tmp_path, "day,open,high,low,close,volume\n2024-01-02,1,1,1,1,1\n"))
    with pytest.raises(ValueError, match="ticker or a csv"):
        data.load_prices()


def test_yahoo_download_with_a_fake_client(monkeypatch):
    """Yahoo's (field, ticker) columns; the unadjusted close is used, not the adjusted one."""
    fields = ["Adj Close", "Close", "High", "Low", "Open", "Volume"]
    raw = pd.DataFrame([[9, 10, 12, 8, 11, 100]], [pd.Timestamp("2024-01-02")],
                       pd.MultiIndex.from_product([fields, ["XYZ"]]))
    calls = []

    def download(ticker, **kwargs):
        calls.append((ticker, kwargs["period"], kwargs["interval"], kwargs["auto_adjust"]))
        return raw if ticker == "XYZ" else raw.iloc[:0]

    monkeypatch.setitem(sys.modules, "yfinance", SimpleNamespace(download=download))
    for period in ("1y", "5y"):
        assert data.load_prices("XYZ", period=period).iloc[0].to_list() == [11, 12, 8, 10, 100]
    assert calls == [("XYZ", "1y", "1d", False), ("XYZ", "5y", "1d", False)]
    with pytest.raises(ValueError, match="no data"):
        data.load_yahoo("NONE")
