import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from quantdesk import forecast as fc
from quantdesk import forecast_sim as sim
from quantdesk.volatility import fit_garch


def market(n=700, seed=1, start="2017-01-02"):
    """Invented prices with changing volatility, and a VIX that is the true variance times 1.3."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n, name="date")
    sd = 0.01 * np.exp(sim._ar1(rng, n, 0.97, 0.4))
    close = 1000 * np.exp(np.cumsum(sd * rng.standard_normal(n)))
    high, low = close * np.exp(sd * rng.uniform(0.2, 1, n)), close * np.exp(-sd * rng.uniform(0.2, 1, n))
    prices = pd.DataFrame({"high": high, "low": low, "close": close}, index=dates)
    return prices, pd.Series(100 * sd * np.sqrt(252 * 1.3), index=dates)


def test_next_variance_by_hand():
    r = pd.Series([0.05, 0.01, -0.02, 0.0, 0.0, 0.0])
    got = fc.next_variance(r, horizon=2)
    assert got[:4].tolist() == pytest.approx([252 / 2 * 0.0005, 252 / 2 * 0.0004, 0, 0])
    assert got[2] == 0 and got[3] == 0  # exactly zero, so that the rule for such windows works
    assert got[4:].isna().all()


def test_target_covers_the_21_days_after_the_day():
    """A constant daily return r gives 252 r^2, and a jump counts for the 21 days before it only."""
    close = pd.Series(100 * np.exp(0.01 * np.arange(100)), index=pd.bdate_range("2020-01-01", periods=100))
    close[60:] *= np.exp(0.10)
    prices = pd.DataFrame({"high": close * 1.01, "low": close * 0.99, "close": close})
    target = fc.build_panel(prices, close * 0 + 20).rows["target"]
    calm, jump = 252 * 0.01**2, 252 / 21 * (20 * 0.01**2 + 0.11**2)
    assert target.iloc[38] == pytest.approx(calm)
    assert target.iloc[39:60].tolist() == pytest.approx([jump] * 21)
    assert target.iloc[60] == pytest.approx(calm)
    assert target.iloc[-21:].isna().all() and target.iloc[-22:-21].notna().all()


def test_inputs_by_hand():
    """ln(H/L) = sqrt(4 ln2) s gives a daily variance of s^2; the averages are over 5 and 21 days."""
    s = 0.01 * np.arange(1, 31)
    close = np.full(30, 100.0)
    width = np.sqrt(4 * np.log(2)) * s
    prices = pd.DataFrame({"high": close * np.exp(width / 2), "low": close * np.exp(-width / 2), "close": close},
                          index=pd.bdate_range("2020-01-01", periods=30))  # fmt: skip
    rows = fc.build_panel(prices, pd.Series(20.0, index=prices.index)).rows
    assert rows["day"].iloc[-1] == pytest.approx(252 * s[-1] ** 2)
    assert rows["week"].iloc[-1] == pytest.approx(252 * (s[-5:] ** 2).mean())
    assert rows["month"].iloc[-1] == pytest.approx(252 * (s[-21:] ** 2).mean())
    assert rows["vix2"].iloc[-1] == pytest.approx(0.04)


BAD_RANGES = {
    "high = low": lambda p, d: [p.at[d, "close"]] * 2,
    "high below low": lambda p, d: [p.at[d, "low"], p.at[d, "high"]],
    "high missing": lambda p, d: [np.nan, p.at[d, "low"]],
    "low is zero": lambda p, d: [p.at[d, "high"], 0.0],
    "close above high": lambda p, d: [p.at[d, "close"] * 0.99, p.at[d, "low"]],
    "close below low": lambda p, d: [p.at[d, "high"], p.at[d, "close"] * 1.0001],
}


@pytest.mark.parametrize("kind", BAD_RANGES)
def test_a_bad_range_counts_as_missing(kind):
    prices, vix = market(60)
    prices["low"] = prices["close"] * 0.98
    prices["high"] = prices["close"] * 1.02
    clean = fc.build_panel(prices, vix).rows
    day = prices.index[40]
    prices.loc[day, ["high", "low"]] = list(BAD_RANGES[kind](prices, day))
    panel = fc.build_panel(prices, vix)
    assert panel.issues["daily range missing, zero or inconsistent"] == [day]
    assert panel.rows.at[day, "day"] == pytest.approx(clean["day"].iloc[39])  # the day before
    assert panel.rows["week"].iloc[40:45].tolist() == pytest.approx([clean["week"].iloc[39]] * 5)  # all ranges alike
    pd.testing.assert_series_equal(panel.rows["target"], clean["target"])


def test_how_many_missing_ranges_the_averages_allow():
    prices, vix = market(120)
    prices.iloc[50:56, 0] = np.nan  # six days in a row
    rows = fc.build_panel(prices, vix).rows
    assert rows["day"].iloc[50:55].notna().all() and np.isnan(rows["day"].iloc[55])  # at most five days old
    assert rows["week"].iloc[50] > 0 and rows["week"].iloc[51:59].isna().all() and rows["week"].iloc[59] > 0
    assert rows["month"].iloc[50:120].notna().all()  # 15 of 21 are left
    prices.iloc[56, 0] = np.nan
    assert fc.build_panel(prices, vix).rows["month"].iloc[56:71].isna().all()  # 14 of 21


def test_missing_vix_close_or_variance():
    prices, vix = market(200)
    dates = prices.index
    vix = vix.copy()
    vix.iloc[50] = 0.0
    vix = vix.drop(dates[60])
    prices.iloc[75, prices.columns.get_loc("close")] = 0.0
    prices.iloc[70, prices.columns.get_loc("close")] = np.nan
    prices.iloc[100:130] = prices.iloc[100].to_numpy()
    panel = fc.build_panel(prices, vix)
    assert panel.rows.index.equals(dates.delete([70, 75]))
    assert panel.rows.at[dates[71], "ret"] == pytest.approx(np.log(prices["close"].iloc[71] / prices["close"].iloc[69]))
    assert panel.issues["S&P 500 close missing on a day with a VIX"] == [dates[70], dates[75]]
    assert panel.issues["VIX missing on a day with an S&P 500 close"] == [dates[50], dates[60]]
    assert panel.issues["variance of the next 21 days is zero"] == list(dates[100:109])
    assert panel.rows["target"].loc[dates[100:109]].isna().all()
    assert panel.rows["vix2"].loc[[dates[50], dates[60]]].isna().all()


def test_lagged_vix_is_the_close_of_the_day_before():
    prices, vix = market(60)
    now, before = (fc.build_panel(prices, vix, vix_lag=k).rows["vix2"] for k in (0, 1))
    assert before.iloc[1:].tolist() == now.iloc[:-1].tolist() and np.isnan(before.iloc[0])


@pytest.mark.parametrize("broken", ["unsorted", "twice"])
def test_dates_must_be_sorted_and_unique(broken):
    prices, vix = market(60)
    bad = vix.iloc[::-1] if broken == "unsorted" else pd.concat([vix, vix.iloc[-1:]])
    with pytest.raises(ValueError, match="sorted and unique"):
        fc.build_panel(prices, bad)
    with pytest.raises(ValueError, match="sorted and unique"):
        fc.build_panel(prices.loc[bad.index], vix)


def test_log_model_against_statsmodels():
    """Coefficients, training rows and the way back from logs, checked with an independent regression."""
    rng = np.random.default_rng(4)
    n, start, h = 200, 100, 21
    x = np.column_stack([np.ones(n), rng.standard_normal((n, 2))])
    y = np.exp(x @ [0.5, 1.0, -0.7] + rng.standard_normal(n) * 0.5)
    x[30, 1], y[40] = np.nan, np.nan
    got = fc.log_model(x, y, start, h)
    assert np.isnan(got[:start]).all()
    for s in range(start, n, h):
        train = np.setdiff1d(np.arange(s - h + 1), [30, 40])  # the last one is s - 21
        fit = sm.OLS(np.log(y[train]), x[train]).fit()
        expected = np.exp(fit.predict(x[s : s + h])) * np.exp(fit.resid).mean()
        assert got[s : s + h] == pytest.approx(expected)


def test_log_model_needs_training_rows():
    x, y = np.ones((100, 1)), np.ones(100)
    with pytest.raises(ValueError, match="only 2 training rows"):
        fc.log_model(x, y, 22)
    assert fc.log_model(x, y, 23)[23] == pytest.approx(1)


@pytest.fixture(scope="module")
def data():
    return market()


@pytest.fixture(scope="module")
def forecasts(data):
    return fc.walk_forward(fc.build_panel(*data), first="2018-12-03")[0]


@pytest.mark.parametrize("last", [500, 510, 519, 520])
def test_no_look_ahead(data, forecasts, last):
    """Replace all data after a day by nonsense: every forecast up to that day must stay the same."""
    prices, vix = data
    prices, vix = prices.copy(), vix.copy()
    rng = np.random.default_rng(9)
    after = len(prices) - last - 1
    prices.iloc[last + 1 :] = prices.iloc[last + 1 :].mul(np.exp(rng.normal(0, 0.2, after)), axis=0)
    vix.iloc[last + 1 :] = rng.uniform(5, 90, after)
    changed, _ = fc.walk_forward(fc.build_panel(prices, vix), first="2018-12-03")
    day = prices.index[last]
    pd.testing.assert_frame_equal(changed.loc[:day, list(fc.MODELS)], forecasts.loc[:day, list(fc.MODELS)])
    assert (changed.loc[day:, "HAR"].iloc[1:] != forecasts.loc[day:, "HAR"].iloc[1:]).any()


def test_the_newest_complete_outcome_is_used(data, forecasts):
    """The first forecast day is a refit. The return of that very day completes the outcome of day t-21."""
    prices, vix = data
    prices = prices.copy()
    start = prices.index.get_loc(forecasts.index[0])
    prices.iloc[start:] *= 1.05
    changed, _ = fc.walk_forward(fc.build_panel(prices, vix), first="2018-12-03", garch=False)
    assert changed["adjusted VIX"].iloc[0] != pytest.approx(forecasts["adjusted VIX"].iloc[0], rel=1e-6)


def test_walk_forward_days_and_models(data, forecasts):
    prices, vix = data
    assert list(forecasts.columns) == [*fc.MODELS, "outcome"]
    assert forecasts.index.equals(prices.index[prices.index >= "2018-12-03"])
    assert forecasts["outcome"].isna().sum() == 21
    assert forecasts["raw VIX"].tolist() == pytest.approx(((vix[forecasts.index] / 100) ** 2).tolist())
    ratio = forecasts["adjusted VIX"] / forecasts["raw VIX"]
    assert 0.5 < ratio.median() < 1  # the VIX was made 30% too high


def test_which_inputs_each_model_uses(data):
    """The first 21 forecasts of the three regressions, computed again with statsmodels."""
    prices, vix = data
    panel = fc.build_panel(prices, vix.drop(prices.index[100:200]))  # HAR could use these days, the others not
    rows, (forecasts, _) = panel.rows, fc.walk_forward(panel, first="2018-12-03", garch=False)
    start = rows.index.get_loc(forecasts.index[0])
    train = rows.iloc[: start - 20].dropna()  # the same days for all three
    inputs = {"adjusted VIX": ["vix2"], "HAR": ["day", "week", "month"], "HAR+VIX": ["day", "week", "month", "vix2"]}
    for model, columns in inputs.items():
        fit = sm.OLS(np.log(train["target"]), sm.add_constant(np.log(train[columns]))).fit()
        new = sm.add_constant(np.log(rows[columns].iloc[start : start + 21]))
        expected = np.exp(fit.predict(new)) * np.exp(fit.resid).mean()
        assert forecasts[model].iloc[:21].tolist() == pytest.approx(expected.tolist())


def test_garch_updates_daily_and_refits_every_21_days(data, forecasts):
    returns = np.log(data[0]["close"]).diff()
    start = data[0].index.get_loc(forecasts.index[0])
    fit = fit_garch(returns.iloc[1 : start + 22])  # the second refit
    h, r = fit.last_variance, returns.to_numpy() * 100
    persistence = fit.alpha + fit.beta
    for k in range(3):
        if k:
            h = fit.omega + fit.alpha * r[start + 21 + k] ** 2 + fit.beta * h
        path = [h]
        for _ in range(20):
            path.append(fit.omega + persistence * path[-1])
        assert forecasts["GARCH"].iloc[21 + k] == pytest.approx(np.mean(path) * 252 / 1e4, rel=1e-6)


def test_garch_is_fitted_to_the_whole_past():
    returns = np.log(market(1300)[0]["close"]).diff()
    fit = fit_garch(returns.iloc[1:1291])
    got = fc.garch_forecasts(returns, 1290)[0]
    assert got[1290] == pytest.approx(fit.forecast_variance(21).mean() * 252 / 1e4)


def test_vix_days_outside_the_price_history_are_not_missing_prices():
    prices, vix = market(60)
    issues = fc.build_panel(prices.iloc[10:50], vix).issues
    assert issues["S&P 500 close missing on a day with a VIX"] == []


def test_a_day_without_vix_is_left_out_for_every_model(data):
    prices, vix = data
    day, training_day = prices.index[600], prices.index[300]
    panel = fc.build_panel(prices, vix.drop([training_day, day]))
    target = fc.training_target(panel.rows)
    assert np.isnan(target[[300, 600]]).all() and np.isfinite(target[[299, 301, 601]]).all()
    got, failed = fc.walk_forward(panel, first="2018-12-03", garch=False)
    assert day not in got.index and prices.index[601] in got.index and failed == 0


def test_no_prices_after_the_first_forecast_day(data):
    with pytest.raises(ValueError, match="no prices from"):
        fc.walk_forward(fc.build_panel(*data), first="2030-01-01")


def test_failed_garch_fits_are_counted(data, monkeypatch):
    import warnings

    def stubborn(returns):
        warnings.warn("The optimizer returned code 4: did not converge", stacklevel=1)
        return fit_garch(returns.iloc[-200:])

    monkeypatch.setattr(fc, "fit_garch", stubborn)
    returns = np.log(data[0]["close"]).diff()
    assert fc.garch_forecasts(returns, 660)[1] == 2


# --- the simulation of the test itself ---


def test_unit_days_have_variance_one():
    ret, width = sim.unit_days(np.random.default_rng(0), 20_000)
    assert ret.var() == pytest.approx(1, abs=0.03)
    assert (width >= np.abs(ret) - 1e-6).all()
    assert 0.8 < (width**2).mean() / (4 * np.log(2)) < 1  # a range seen every five minutes is a little too small


@pytest.fixture(scope="module")
def days():
    return sim.unit_days(np.random.default_rng(0), 20_000)


def test_without_noise_the_vix_is_the_expected_variance(days):
    """On average the outcome equals the VIX squared, at high and at low levels: the VIX is unbiased."""
    rows = pd.concat([sim.world(np.random.default_rng(k), days, 9000, phi=0.6) for k in range(12)]).dropna()
    ratio = rows["target"] / rows["vix2"]
    high = rows["vix2"] > rows["vix2"].median()
    assert ratio[high].mean() == pytest.approx(1, abs=0.03)
    assert ratio[~high].mean() == pytest.approx(1, abs=0.03)


def test_invented_ranges_measure_the_variance(days):
    """The Parkinson variance is, on average, the variance of the returns; a little less in five-minute steps."""
    rows = pd.concat([sim.world(np.random.default_rng(k), days, 9000, phi=0.6) for k in range(6)]).dropna()
    assert 0.85 < rows["day"].mean() / rows["target"].mean() < 1


def test_unrelated_signal_rarely_predicts_cndr():
    runs = np.array([sim.cndr_run(k, 0.97, n=1500) for k in range(60)])
    assert runs[:, 0].mean() < 0.2 and (runs[:, 1] <= runs[:, 0]).all()


def test_noise_in_the_vix_makes_past_prices_useful(monkeypatch, days):
    monkeypatch.setattr(sim, "_DAYS_POOL", list(days))
    runs = {
        noise: np.array([sim.one_run(k, 0.98, noise, n=4000, start=2000) for k in range(6)]) for noise in (0.0, 0.8)
    }
    assert runs[0.0][:, 1].mean() < 0.002
    assert (runs[0.8][:, 1] > 0).all() and runs[0.8][:, 0].mean() > 2


def test_critical_value_is_never_easier_than_the_usual_test():
    low, high = np.linspace(-3, 1, 1001), np.linspace(-3, 5, 1001)
    assert sim.critical_value({0.97: low}) == pytest.approx(1.96, abs=0.001)
    assert sim.critical_value({0.97: low, 0.98: high}) == pytest.approx(4.8)


def test_detectable_gain():
    assert sim.detectable([0, 1, 2, 3], [0.0, 0.5, 0.9, 1.0]) == pytest.approx(1.75)
    assert sim.detectable([1, 2], [0.85, 1.0]) == 1
    assert np.isnan(sim.detectable([1, 2], [0.1, 0.2]))
