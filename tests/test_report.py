from datetime import date, timedelta

from quantdesk.cli import main
from quantdesk.report import OptionsConfig, build_report


def test_report_markdown(prices):
    opt = OptionsConfig(expiry=date.today() + timedelta(days=90), iv=0.5)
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
