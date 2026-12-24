import inspect
from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from quantdesk import cli, data, montecarlo, options, stats, volatility
from quantdesk.cli import main
from quantdesk.report import OptionsConfig, Report, build_report, strike_grid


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


def test_every_report_row_shows_its_own_value():
    """A report filled with distinct made-up numbers: each row must print the right ones."""
    ind = dict(close=50, rsi14=61, rsi_percentile=0.72, zscore20=1.23, pctb20=0.81, sma20=48, sma50=47, sma200=46,
               atr14=2, cmf20=0.123, mfi14=55, updown_vol20=1.34, obv_change20=1234567, vwap_all=45.5,
               volume_share_above_price=0.17)
    vol = dict(vol_cc20=0.21, vol_cc60=0.22, vol_all=0.23, vol_parkinson20=0.24, vol_gk20=0.25,
               skew=-0.31, excess_kurtosis=4.2)
    # h = 1 tomorrow and 0.5 per day of decay towards 9: daily variances 1, 5, 7, 8, ...
    garch = volatility.GarchFit(omega=4.5, alpha=0.1, beta=0.4, nu=5, last_variance=1.0, last_return=0.0)
    tests = dict(ljung_box_p=0.111, vr5=(1.05, 0.222), vr10=(1.10, 0.333))
    mc = pd.DataFrame({"median": [49.5]}, index=["Bootstrap"])
    md = Report("ABC", "2025-06-30", ind, vol, garch, tests, mc).to_markdown()
    cells = [[c.strip() for c in line.strip("| ").split("|")] for line in md.splitlines() if line.startswith("|")]
    rows = {c[0]: c[1] for c in cells if len(c) == 2}
    day1 = np.sqrt(252) / 100
    day21 = np.sqrt((9 - 8 * 0.5 ** np.arange(21)).mean() * 252) / 100
    expected = {
        "Close": "50.00",
        "RSI(14) / percentile in sample": "61.0 / 72%",
        "20-day z-score / %B": "+1.23 / 0.81",
        "SMA 20 / 50 / 200": "48.00 / 47.00 / 46.00",
        "ATR(14)": "2.00 (4.0% of price)",
        "Chaikin money flow (20d)": "+0.123",
        "Money flow index (14d)": "55.0",
        "Up/down volume ratio (20d)": "1.34",
        "OBV change (20d)": "1,234,567",
        "VWAP over sample": "45.50",
        "Share of sample volume traded above today's price": "17%",
        "Close-to-close 20d / 60d / sample": "21% / 22% / 23%",
        "Parkinson 20d / Garman-Klass 20d": "24% / 25%",
        "GARCH(1,1)-t alpha / beta / persistence": "0.100 / 0.400 / 0.500",
        "GARCH forecast next day / next 21d": f"{day1:.0%} / {day21:.0%}",
        "Skew / excess kurtosis": "-0.31 / 4.20",
        "Ljung-Box (10 lags) p-value": "0.111",
        "Variance ratio q=5 (VR, p)": "1.05, 0.222",
        "Variance ratio q=10 (VR, p)": "1.10, 0.333",
    }
    assert {k: rows.get(k) for k in expected} == expected


def test_report_runs_each_analysis_with_its_own_settings(prices):
    """The functions have their own tests; this checks that the report calls them as its labels say."""
    rep = build_report(prices, "TEST", sims=500, seed=3)
    r, s0 = volatility.log_returns(prices["close"]), prices["close"].iloc[-1]
    fit = volatility.fit_garch(r)
    assert rep.tests["ljung_box_p"] == stats.ljung_box_p(r, lags=10)
    assert rep.tests["vr5"] == stats.variance_ratio(r, 5) and rep.tests["vr10"] == stats.variance_ratio(r, 10)
    paths = {
        "Bootstrap": montecarlo.block_bootstrap(r, s0, 63, n=500, seed=3),
        "GARCH-t": montecarlo.garch_t(fit, s0, 63, n=500, seed=4),
    }
    assert list(rep.monte_carlo.index) == [(m, d) for m in paths for d in (5, 21, 63)]
    for (model, days), row in rep.monte_carlo.iterrows():
        end = paths[model][:, days - 1]
        assert row["median"] == pytest.approx(np.median(end)) and row["q05"] == pytest.approx(np.percentile(end, 5))
        assert row["p_up"] == pytest.approx((end > s0).mean())


def test_option_results_average_both_models_and_are_ranked(prices, monkeypatch):
    """Bootstrap ends at 30 and GARCH at 19: a 20 call sold on expiry is worth 10 and 0, on average 5."""
    monkeypatch.setattr(montecarlo, "block_bootstrap", lambda r, s0, h, n, seed: np.full((n, h), 30.0))
    monkeypatch.setattr(montecarlo, "garch_t", lambda fit, s0, h, n, seed: np.full((n, h), 19.0))
    opt = OptionsConfig(prices.index[-1].date() + timedelta(days=11), 0.5, half_spread=0, commission=0,
                        strikes=[20.0, 25.0])
    res = build_report(prices, "TEST", sims=10, opt=opt, hold_trading_days=8).options
    row = res.loc["Long call 20"]
    # the GARCH leg loses the entry cost, the bootstrap leg earns 1000 dollars minus the entry cost
    assert row["expected_pnl"] == pytest.approx(500 - row["entry_cost"])
    assert row["p_profit"] == pytest.approx(0.5)
    assert res["expected_return"].is_monotonic_decreasing


@pytest.mark.parametrize("price", [0.25, 0.4, 3.0, 7.77, 12.5, 21.14, 187.0, 1234.0])
def test_strikes_surround_the_price_and_stay_apart(price):
    grid = strike_grid(price)
    assert len(grid) == 6
    assert 0.85 * price <= grid[0] < price < grid[-1] <= 1.25 * price
    assert min(abs(k - price) for k in grid) <= 0.025 * price + 1e-9  # half a step


def test_strikes_of_a_twenty_dollar_stock():
    assert strike_grid(20.0) == [18, 19, 20, 21, 22, 24]


def test_penny_stock_has_no_zero_strike():
    assert strike_grid(0.005) == [0.01]


@pytest.mark.parametrize("scale", [0.02, 0.15])
def test_cheap_stock_gets_a_full_option_table(prices, scale):
    cheap = prices * [scale, scale, scale, scale, 1]
    opt = OptionsConfig(expiry=prices.index[-1].date() + timedelta(days=90), iv=0.5)
    table = build_report(cheap, "TEST", sims=200, opt=opt).options
    assert len(table) == 6 + 15  # six calls and every pair as a spread
    assert np.isfinite(table.to_numpy()).all()


def test_touch_levels_are_three_average_ranges_away(prices):
    rep = build_report(prices, "TEST", sims=200)
    s0, atr = rep.indicators["close"], rep.indicators["atr14"]
    levels = [float(c.removeprefix("touch_")) for c in rep.monte_carlo.columns if c.startswith("touch_")]
    assert levels == pytest.approx([s0 + 3 * atr, s0 - 3 * atr], abs=0.0051)
    assert "daily close at or beyond" in rep.to_markdown()


@pytest.mark.parametrize(
    "args, message",
    [
        (["--hold", "0"], "--hold"),
        (["--sims", "0"], "--sims"),
        (["--iv", "0", "--expiry", "2026-06-19"], "--iv"),
        (["--iv", "51", "--expiry", "2026-06-19"], "0.51 means 51%"),
        (["--half-spread", "-1"], "--half-spread"),
        (["--commission", "-1"], "--commission"),
        (["--expiry", "19.06.2026"], "--expiry"),
        (["--expiry", "2026-06-19"], "needs both"),
        (["--iv", "0.5"], "needs both"),
    ],
)
def test_cli_rejects_bad_input(args, message, capsys):
    with pytest.raises(SystemExit):
        main(["report", "T", "--csv", "unused.csv", *args])
    assert message in capsys.readouterr().err


def test_cli_hold_reaches_the_option_table(prices, tmp_path, capsys):
    """The expiry is 11 days away: a hold of 8 trading days just fits, 9 do not."""
    csv = tmp_path / "p.csv"
    prices.rename_axis("date").to_csv(csv)
    expiry = (prices.index[-1] + timedelta(days=11)).date().isoformat()
    args = ["report", "T", "--csv", str(csv), "--sims", "100", "--expiry", expiry, "--iv", "0.5", "--hold"]
    main([*args, "8"])
    assert "Option candidates" in capsys.readouterr().out
    with pytest.raises(ValueError, match="needs 12"):
        main([*args, "9"])


def test_documented_cost_defaults():
    """README: 5 cents half spread and 0.65 dollars per contract, the same from Python and the command line."""
    ev = inspect.signature(options.evaluate).parameters
    opt = OptionsConfig(expiry=None, iv=0.5)
    assert (opt.half_spread, opt.commission) == (0.05, 0.65)
    assert (ev["half_spread"].default, ev["commission"].default) == (0.05, 0.65)
    assert ev["r"].default == opt.rate and ev["hold_trading_days"].default == 8


def test_cli_uses_the_python_defaults(prices, tmp_path, monkeypatch):
    """Every setting that the command line passes on must equal the default of ``build_report``."""
    csv = tmp_path / "p.csv"
    prices.rename_axis("date").to_csv(csv)
    calls = []

    def record(*args, **kwargs):
        calls.append(inspect.signature(build_report).bind(*args, **kwargs))
        return SimpleNamespace(to_markdown=lambda: "")

    monkeypatch.setattr(cli, "build_report", record)
    main(["report", "test", "--csv", str(csv), "--expiry", "2026-06-19", "--iv", "0.5"])
    main(["report", "test", "--csv", str(csv)])
    with_options, without = (dict(c.arguments) for c in calls)
    assert with_options.pop("opt") == OptionsConfig(date(2026, 6, 19), 0.5) and without.pop("opt") is None
    defaults = {k: p.default for k, p in inspect.signature(build_report).parameters.items()}
    for settings in (with_options, without):
        pd.testing.assert_frame_equal(settings.pop("df"), prices, check_freq=False, check_names=False)
        assert settings.pop("ticker") == "TEST"
        assert settings == {k: defaults[k] for k in settings}


def test_report_from_a_csv_has_the_same_numbers(prices, tmp_path):
    """Some pandas versions change the last digit when reading a CSV, and the GARCH fit reacts to it.

    Everything computed directly must agree closely. Alpha and beta may trade off against each other, so
    the fit is compared through its forecasts. The smallest change in the fitted tail parameter gives the
    GARCH simulation other random draws, so its results only agree within the simulation error.
    """
    csv = tmp_path / "p.csv"
    prices.rename_axis("date").to_csv(csv)
    opt = OptionsConfig(prices.index[-1].date() + timedelta(days=90), 0.5)
    a = build_report(prices, "TEST", sims=20000, opt=opt)
    b = build_report(data.load_csv(csv), "TEST", sims=20000, opt=opt)
    assert a.as_of == b.as_of
    assert b.indicators == pytest.approx(a.indicators, rel=1e-6)
    assert b.volatility == pytest.approx(a.volatility, rel=1e-6)
    for key in a.tests:
        assert b.tests[key] == pytest.approx(a.tests[key], rel=1e-6)
    for horizon in (1, 21):
        assert b.garch.forecast_vol(horizon) == pytest.approx(a.garch.forecast_vol(horizon), rel=0.02)
    prices_at = ["q05", "q25", "median", "q75", "q95"]
    pd.testing.assert_frame_equal(a.monte_carlo[prices_at], b.monte_carlo[prices_at], rtol=0.03)
    chances = a.monte_carlo.drop(columns=prices_at) - b.monte_carlo.drop(columns=prices_at)
    assert chances.abs().max().max() < 5 * np.sqrt(2 * 0.25 / 20000)  # five standard errors
    pd.testing.assert_series_equal(a.options["entry_cost"], b.options["entry_cost"].loc[a.options.index], rtol=1e-6)
    gap = (a.options["expected_pnl"] - b.options["expected_pnl"]).abs() / a.options["max_risk"]
    assert gap.max() < 0.02


def test_hold_reaches_the_evaluation(prices, monkeypatch):
    """Paths rise by one dollar a day from 20, so a 1-dollar call held to expiry is worth 19 plus the hold."""
    ramp = np.tile(20.0 + np.arange(1, 64), (10, 1))
    monkeypatch.setattr(montecarlo, "block_bootstrap", lambda *a, **k: ramp)
    monkeypatch.setattr(montecarlo, "garch_t", lambda *a, **k: ramp)
    for hold, days in ((3, 4), (10, 14)):
        expiry = prices.index[-1].date() + timedelta(days=days)
        opt = OptionsConfig(expiry, 0.5, half_spread=0, commission=0, strikes=[1.0])
        row = build_report(prices, "TEST", sims=10, opt=opt, hold_trading_days=hold).options.iloc[0]
        assert row["expected_pnl"] + row["entry_cost"] == pytest.approx((19 + hold) * 100)
