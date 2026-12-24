import numpy as np
import pandas as pd
import pytest

from quantdesk import rotation
from quantdesk.cli import main


@pytest.fixture
def themes():
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2023-01-02", periods=700)
    drift = np.array([0.002, 0.0, -0.002])
    return pd.DataFrame(100 * np.exp(np.cumsum(drift + rng.normal(0, 0.008, (700, 3)), axis=0)), idx, list("ABC"))


def test_holds_the_winner_and_never_the_loser(themes):
    res = rotation.backtest(themes, top_n=1)
    assert (res.targets["A"] == 1).mean() > 0.9
    assert (res.targets["C"] == 0).all()


def test_falling_market_goes_to_cash(themes):
    falling = themes[["C"]].assign(D=themes["C"] * 1.1)
    res = rotation.backtest(falling, top_n=2)
    assert res.targets.to_numpy().sum() == 0
    assert (res.returns == 0).all()


def test_no_lookahead(themes):
    """Changing prices after a date must not change anything decided or earned up to that date.

    Every theme gets its own random future, so the ranking changes too, and the dates include the
    days around each rebalance, where a leak of a single day matters.
    """
    base = rotation.backtest(themes)
    rng = np.random.default_rng(0)
    month_ends = [themes.index.get_loc(d) for d in base.targets.index[1:-1]]
    for cut in sorted({m + k for m in month_ends for k in (-1, 0, 1)}):
        changed = themes.copy()
        changed.iloc[cut + 1 :] *= np.exp(rng.normal(0, 0.3, (len(themes) - cut - 1, themes.shape[1])))
        res, day = rotation.backtest(changed), themes.index[cut]
        pd.testing.assert_series_equal(base.returns.loc[:day], res.returns.loc[:day])
        pd.testing.assert_frame_equal(base.targets.loc[:day], res.targets.loc[:day])


def test_signal_trades_at_the_next_close():
    """Signal at the close of day 1, trade at the close of day 2, first return on day 3.

    The look-ahead test cannot see a trade at the signal's own close, so the day is checked here.
    """
    idx = pd.bdate_range("2024-01-01", periods=5)
    prices = pd.DataFrame({"A": 100 * np.cumprod([1, 1.10, 1.20, 1.30, 1.40])}, idx)
    targets = pd.DataFrame({"A": [1.0]}, idx[[1]])
    net, turnover = rotation.strategy_returns(prices, targets, cost_bps=20)
    assert net.to_numpy() == pytest.approx([0, 0, 0, 0.30 - 0.0020, 0.40])
    assert turnover.to_numpy() == pytest.approx([0, 0, 0, 1, 0])


def test_switching_themes_pays_both_sides():
    idx = pd.bdate_range("2024-01-01", periods=6)
    prices = pd.DataFrame(100.0, idx, ["A", "B"])
    targets = pd.DataFrame({"A": [1.0, 0.0], "B": [0.0, 1.0]}, idx[[0, 2]])
    net, _ = rotation.strategy_returns(prices, targets, cost_bps=15)
    assert net.to_numpy() == pytest.approx([0, 0, -0.0015, 0, -0.0030, 0])


def test_rebalance_dates_skip_the_unfinished_month():
    dates = rotation.rebalance_dates(pd.bdate_range("2024-01-02", "2024-03-14"))
    assert list(dates) == [pd.Timestamp("2024-01-31"), pd.Timestamp("2024-02-29")]


def test_momentum_score_by_hand():
    """Day 4 against days 3 and 2: (120/100 - 1 + 120/80 - 1) / 2 = 0.35."""
    prices = pd.DataFrame({"A": [90.0, 80.0, 100.0, 120.0, 500.0]})
    assert rotation.momentum_scores(prices, (1, 2))["A"].iloc[3] == pytest.approx(0.35)


def test_random_picks_of_all_themes_equal_the_strategy(themes):
    """When every theme is held there is nothing to pick, so all random Sharpe ratios are the same."""
    res = rotation.backtest(themes, top_n=3)
    sharpes = rotation.random_pick_sharpes(themes, res, top_n=3, n=3)
    assert res.targets.to_numpy().sum() > 0
    assert sharpes == pytest.approx(np.full(3, res.metrics["sharpe"]))


def test_costs_reduce_returns(themes):
    free = rotation.backtest(themes, cost_bps=0).returns.sum()
    assert rotation.backtest(themes, cost_bps=50).returns.sum() < free


def test_metrics_drawdown_counts_first_day_loss():
    m = rotation.metrics(pd.Series([-0.1, 0.05, 0.05]))
    assert m["max_drawdown"] == pytest.approx(-0.1)


def test_missing_prices_rejected(themes):
    themes.iloc[10, 0] = np.nan
    with pytest.raises(ValueError):
        rotation.backtest(themes)


def test_cli_rotation(themes, tmp_path, capsys):
    csv = tmp_path / "themes.csv"
    themes.assign(SPY=themes.mean(axis=1)).rename_axis("date").to_csv(csv)
    main(["rotation", "--csv", str(csv), "--top", "1"])
    out = capsys.readouterr().out
    assert "Ranking today" in out and "Benchmark (SPY)" in out


def test_unsorted_or_duplicate_dates_rejected(themes):
    with pytest.raises(ValueError, match="sorted"):
        rotation.backtest(themes.iloc[::-1])
    with pytest.raises(ValueError, match="sorted"):
        rotation.backtest(themes.iloc[[0, *range(len(themes))]])


def test_cli_rotation_accepts_newest_first(themes, tmp_path, capsys):
    data = themes.iloc[:360].assign(SPY=themes.mean(axis=1)).rename_axis("date")  # short, so it runs fast
    outputs = []
    for name, frame in (("old_first", data), ("new_first", data.iloc[::-1])):
        frame.to_csv(tmp_path / f"{name}.csv")
        main(["rotation", "--csv", str(tmp_path / f"{name}.csv"), "--top", "1"])
        outputs.append(capsys.readouterr().out)
    assert outputs[0] == outputs[1]


def test_sharpe_by_hand():
    """Returns of 1% and 3%: mean 0.02, sample deviation 0.01 * sqrt(2), so sqrt(2) * sqrt(252)."""
    assert rotation.metrics(pd.Series([0.01, 0.03]))["sharpe"] == pytest.approx(np.sqrt(2 * 252))


def test_target_weights_by_hand():
    """Top two of three by score; the second one is below its trend, so its half stays in cash."""
    day = pd.DatetimeIndex(["2024-01-31"])
    scores = pd.DataFrame({"A": [0.1], "B": [0.3], "C": [0.2]}, day)
    trend_ok = pd.DataFrame({"A": [True], "B": [True], "C": [False]}, day)
    assert rotation.target_weights(scores, trend_ok, day, 2).loc[day[0]].to_dict() == {"A": 0, "B": 0.5, "C": 0}


def test_metrics_by_hand():
    """Half a year of +0.1% and -0.05% days: growth is squared to get a year."""
    m = rotation.metrics(pd.Series([0.001, -0.0005] * 63))
    assert m["cagr"] == pytest.approx((1.001 * 0.9995) ** 126 - 1)
    assert m["vol"] == pytest.approx(0.00075 * np.sqrt(126 / 125) * np.sqrt(252))
    assert m["max_drawdown"] == pytest.approx(-0.0005)


def test_ranking_puts_the_strongest_first(themes):
    table = rotation.backtest(themes).current()
    last = themes.iloc[-1]
    by_hand = sum(last / themes.iloc[-1 - n] - 1 for n in (63, 126, 252)) / 3
    assert list(table.index) == ["A", "B", "C"]
    assert table["score"].to_dict() == pytest.approx(by_hand.to_dict())


def test_comparison_table_by_hand(themes, monkeypatch):
    """The benchmark rows are recomputed from raw prices; three of four random picks are worse."""
    spy = (themes["B"] * 2).rename("SPY")
    res = rotation.backtest(themes)
    sharpe = res.metrics["sharpe"]
    fake = np.array([sharpe - 1, sharpe - 2, sharpe - 3, sharpe + 1])
    monkeypatch.setattr(rotation, "random_pick_sharpes", lambda *args: fake)
    md = rotation.to_markdown(themes, spy)
    assert "The ranking beat 75% of random theme picks" in md

    def row(label):
        line = next(x for x in md.splitlines() if x.startswith(f"| {label}"))
        return [float(x) for x in line.strip("| ").split("|")[1:]]

    def by_hand(daily):
        wealth = np.cumprod(1 + daily)
        peak = np.maximum.accumulate(np.r_[1.0, wealth])[1:]
        vol = daily.std(ddof=1) * 252**0.5
        return [wealth[-1] ** (252 / len(daily)) - 1, vol, daily.mean() * 252 / vol, (wealth / peak - 1).min()]

    days = len(res.returns)
    p = themes.to_numpy()[-days - 1 :]
    daily = p[1:] / p[:-1] - 1
    assert row("All themes, equal weight") == pytest.approx(by_hand(daily.mean(axis=1)), abs=0.0051)
    assert row("Benchmark (SPY)") == pytest.approx(by_hand(daily[:, 1]), abs=0.0051)
    assert row("Rotation (top 2)") == pytest.approx(by_hand(res.returns.to_numpy()), abs=0.0051)


def test_doubling_costs_doubles_the_drag(themes):
    free, one, two = (rotation.backtest(themes, cost_bps=c) for c in (0, 10, 20))
    drag = (free.returns - one.returns).to_numpy()
    assert drag == pytest.approx((one.turnover * 0.0010).to_numpy()) and drag.sum() > 0
    assert (free.returns - two.returns).to_numpy() == pytest.approx(2 * drag)


def test_trend_filter_compares_with_the_moving_average(themes):
    res = rotation.backtest(themes, trend_window=100)
    p = themes.to_numpy()
    for i in (300, 450, 699):
        assert res.trend_ok.iloc[i].to_list() == list(p[i] > p[i - 99 : i + 1].mean(axis=0))


def test_random_picks_hold_the_requested_number(themes, monkeypatch):
    """Random picks must use the same number of themes, the same dates and the trend filter."""
    res = rotation.backtest(themes, top_n=2)
    seen = []
    original = rotation.strategy_returns
    monkeypatch.setattr(rotation, "strategy_returns", lambda p, t, c: seen.append((t, c)) or original(p, t, c))
    rotation.random_pick_sharpes(themes, res, top_n=2, cost_bps=33, n=20)
    assert len({tuple(t.to_numpy().ravel()) for t, _ in seen}) > 1
    for targets, cost in seen:
        assert cost == 33 and targets.index.equals(res.targets.index)
        assert set(np.unique(targets)) <= {0, 0.5} and (targets.sum(axis=1) <= 1).all()
        assert not targets.to_numpy()[~res.trend_ok.loc[targets.index].to_numpy()].any()


def test_report_shows_the_weights_and_cash(themes):
    """C always falls, so with all three themes requested its third stays in cash."""
    md = rotation.to_markdown(themes, themes["B"].rename("SPY"), top_n=3, n=2)
    targets = rotation.backtest(themes, top_n=3).targets
    held = ", ".join(f"{k} 33%" for k, v in targets.iloc[-1].items() if v > 0)
    assert f"Weights set on {targets.index[-1]:%Y-%m-%d}: {held}; cash {1 - targets.iloc[-1].sum():.0%}." in md
    assert "A 33%" in md and "C 33%" not in md


@pytest.mark.parametrize("top_n", [0, 4])
def test_impossible_number_of_themes_rejected(themes, top_n):
    with pytest.raises(ValueError, match="top_n"):
        rotation.backtest(themes, top_n=top_n)


def test_too_little_history_rejected(themes):
    with pytest.raises(ValueError, match="not enough history"):
        rotation.backtest(themes.iloc[:255])


def test_cli_rotation_options(themes, tmp_path, capsys):
    csv = tmp_path / "t.csv"
    themes.iloc[:360].assign(IDX=themes["B"]).rename_axis("date").to_csv(csv)
    main(["rotation", "--csv", str(csv), "--benchmark", "IDX", "--top", "3", "--cost-bps", "40"])
    out = capsys.readouterr().out
    assert "Rotation (top 3)" in out and "Benchmark (IDX)" in out and "after 40 bps" in out
    with pytest.raises(SystemExit):
        main(["rotation", "--csv", str(csv)])  # there is no SPY column
    assert "'SPY' is not in" in capsys.readouterr().err


def test_first_signal_and_first_return_day(themes):
    """The first signal is the first month end with 252 days of history; returns start two days later."""
    res = rotation.backtest(themes)
    month_ends = [i for i in range(252, 699) if themes.index[i].month != themes.index[i + 1].month]
    assert list(res.targets.index) == list(themes.index[month_ends])
    assert res.returns.index[0] == themes.index[month_ends[0] + 2] and res.returns.index[-1] == themes.index[-1]


def test_current_trend_flag_is_the_latest_one(themes):
    changed = themes.copy()
    changed.iloc[-1] *= [0.1, 1.0, 10.0]  # the winner crashes and the loser jumps on the last day
    flags = rotation.backtest(changed).current()["above_trend"]
    assert not flags["A"] and flags["C"]


def test_report_uses_the_given_cost(themes):
    """The rotation row must equal a backtest at the same cost, and a high cost must lower it."""

    def shown(cost):
        md = rotation.to_markdown(themes, themes["B"].rename("SPY"), cost_bps=cost, n=2)
        line = next(x for x in md.splitlines() if x.startswith("| Rotation"))
        return float(line.split("|")[2])

    for cost in (0, 300):
        assert shown(cost) == pytest.approx(rotation.backtest(themes, cost_bps=cost).metrics["cagr"], abs=0.0051)
    assert shown(300) < shown(0) - 0.02


def test_report_shows_the_latest_weights(themes):
    """A and C swap their returns half way, so the first and the last holding differ."""
    r = themes.pct_change().fillna(0.0)
    r.iloc[350:] = r.iloc[350:][["C", "B", "A"]].to_numpy()
    swapped = 100 * (1 + r).cumprod()
    targets = rotation.backtest(swapped, top_n=1).targets
    assert targets.iloc[0]["A"] == 1 and targets.iloc[-1]["C"] == 1
    assert ": C 100%; cash 0%." in rotation.to_markdown(swapped, themes["B"].rename("SPY"), top_n=1, n=2)


def test_cli_does_not_trade_the_benchmark(themes, tmp_path, capsys):
    """The benchmark is the strongest column by far, but it must not appear in the ranking."""
    csv = tmp_path / "t.csv"
    themes.iloc[:360].assign(SPY=100 * 1.01 ** np.arange(360)).rename_axis("date").to_csv(csv)
    main(["rotation", "--csv", str(csv), "--top", "1"])
    out = capsys.readouterr().out
    ranking = out.split("## Ranking today")[1].split("Weights set on")[0]
    assert "| A " in ranking and "SPY" not in ranking
