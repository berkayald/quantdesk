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
