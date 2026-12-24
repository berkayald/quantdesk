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


def test_option_costs_reach_the_report(prices):
    """A spread has two contracts: 2 * (0.10 * 100 + 0.65) dollars on top of the model price."""

    def entry_cost(half_spread, commission):
        expiry = prices.index[-1].date() + timedelta(days=90)
        opt = OptionsConfig(expiry, 0.5, half_spread=half_spread, commission=commission, strikes=[20.0, 24.0])
        return build_report(prices, "TEST", sims=500, opt=opt).options.loc["Bull call 20/24", "entry_cost"]

    assert entry_cost(0.10, 0.65) - entry_cost(0.0, 0.0) == pytest.approx(21.30)


def test_cli_passes_option_costs_on(prices, tmp_path, capsys):
    csv = tmp_path / "p.csv"
    prices.rename_axis("date").to_csv(csv)
    expiry = (prices.index[-1] + timedelta(days=90)).date().isoformat()

    def entry_cost(*costs):
        main(["report", "T", "--csv", str(csv), "--sims", "200", "--expiry", expiry, "--iv", "0.5", *costs])
        rows = [line for line in capsys.readouterr().out.splitlines() if line.startswith("| Long call")]
        return {row.split("|")[1]: float(row.split("|")[2]) for row in rows}

    free = entry_cost("--half-spread", "0", "--commission", "0")
    paid = entry_cost("--half-spread", "0.2", "--commission", "3")
    assert free and all(paid[k] - free[k] == pytest.approx(23, abs=0.011) for k in free)
