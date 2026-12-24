from datetime import timedelta

import pytest

from quantdesk import options
from quantdesk.cli import main
from quantdesk.report import OptionsConfig, build_report


def test_report_markdown(prices):
    opt = OptionsConfig(expiry=prices.index[-1].date() + timedelta(days=90), iv=0.5)
    rep = build_report(prices, "TEST", sims=2000, opt=opt)
    md = rep.to_markdown()
    assert "# TEST quant report" in md
    assert "Monte Carlo" in md and "Option candidates" in md


def test_cli_with_csv(prices, tmp_path):
    csv = tmp_path / "p.csv"
    prices.rename_axis("date").to_csv(csv)
    out = tmp_path / "r.md"
    main(["report", "TEST", "--csv", str(csv), "--sims", "1000", "--out", str(out)])
    assert out.read_text().startswith("# TEST quant report")


def test_expiry_is_counted_from_the_last_price(prices):
    """An old CSV must give the same option prices on whichever day the report is run."""
    last = prices.index[-1].date()
    opt = OptionsConfig(last + timedelta(days=90), iv=0.5, strikes=[20.0], half_spread=0.0, commission=0.0)
    res = build_report(prices, "TEST", sims=500, opt=opt)
    price = float(options.bs_price(prices["close"].iloc[-1], 20.0, 90 / 365, opt.rate, 0.5))
    assert res.options.loc["Long call 20", "entry_cost"] == pytest.approx(price * 100)


@pytest.mark.parametrize("days", [-10, 0, 10])
def test_expiry_before_the_end_of_the_hold_is_rejected(prices, days):
    opt = OptionsConfig(expiry=prices.index[-1].date() + timedelta(days=days), iv=0.5)
    with pytest.raises(ValueError, match="after the last price"):
        build_report(prices, "TEST", sims=500, opt=opt)
