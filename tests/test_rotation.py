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
    """Changing prices after a date must not change anything decided or earned up to that date."""
    cut = themes.index[500]
    changed = themes.copy()
    changed.loc[changed.index > cut] *= np.linspace(1, 5, (changed.index > cut).sum())[:, None]
    a, b = rotation.backtest(themes), rotation.backtest(changed)
    pd.testing.assert_series_equal(a.returns.loc[:cut], b.returns.loc[:cut])
    pd.testing.assert_frame_equal(a.targets.loc[:cut], b.targets.loc[:cut])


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
    data = themes.assign(SPY=themes.mean(axis=1)).rename_axis("date")
    outputs = []
    for name, frame in (("old_first", data), ("new_first", data.iloc[::-1])):
        frame.to_csv(tmp_path / f"{name}.csv")
        main(["rotation", "--csv", str(tmp_path / f"{name}.csv"), "--top", "1"])
        outputs.append(capsys.readouterr().out)
    assert outputs[0] == outputs[1]
