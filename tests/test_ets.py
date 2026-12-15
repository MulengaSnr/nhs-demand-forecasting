"""Tests for ETS. They check behaviour, since the fit has no hand-made answer."""

import numpy as np
import pandas as pd
import pytest

from nhs_forecast.evaluation.backtest import run_backtest
from nhs_forecast.models.ets import ets

COVID = ("2020-03", "2021-03")
BOUNDS = ["point", "lower_80", "upper_80", "lower_95", "upper_95"]


def make_history(start="2016-01", end="2022-12", level=1000.0, noise=0.01, seed=0):
    """Monthly counts: 10% busier per day in July, 10% quieter in January."""
    months = pd.period_range(start, end, freq="M")
    rng = np.random.default_rng(seed)
    season = 1 - 0.1 * np.cos(2 * np.pi * (months.month - 1) / 12)
    rate = level * season * np.exp(rng.normal(0, noise, len(months)))
    return pd.DataFrame({"A": rate * months.days_in_month}, index=months)


def with_shock(history, size=0.5):
    """Multiply the COVID months by ``size``."""
    out = history.copy()
    out.loc[COVID[0] : COVID[1]] *= size
    return out


def values(forecasts):
    """Forecast numbers in a fixed order."""
    return forecasts.sort_values(["region", "horizon"])[BOUNDS].to_numpy()


def row(forecasts, horizon, region="A"):
    """One forecast."""
    match = (forecasts["region"] == region) & (forecasts["horizon"] == horizon)
    assert match.sum() == 1
    return forecasts[match].iloc[0]


# --- the point forecast ---
def test_point_follows_the_season():
    out = ets(make_history(), 12)
    assert row(out, 1)["point"] == pytest.approx(900 * 31, rel=0.02)  # January
    assert row(out, 7)["point"] == pytest.approx(1100 * 31, rel=0.02)  # July


def test_point_allows_for_leap_years():
    out = ets(make_history(end="2023-12", noise=0.002), 2)
    february = 1 - 0.1 * np.cos(2 * np.pi / 12)
    assert row(out, 2)["point"] == pytest.approx(1000 * february * 29, rel=0.01)


def test_there_is_no_trend():
    # Demand grew 1% a month. Without a trend, the forecast stays level.
    months = pd.period_range("2016-01", "2021-12", freq="M")
    steps = np.random.default_rng(1).normal(0.01, 0.005, len(months))
    rate = 1000 * np.exp(np.cumsum(steps))
    out = ets(pd.DataFrame({"A": rate * months.days_in_month}, index=months), 12)
    assert row(out, 12)["point"] / row(out, 1)["point"] < 1.05


# --- the intervals ---
def test_log_intervals_are_symmetric_in_percent():
    r = row(ets(make_history(), 3), 3)
    for level in (80, 95):
        up, down = r[f"upper_{level}"] / r["point"], r["point"] / r[f"lower_{level}"]
        assert up == pytest.approx(down)


def test_additive_intervals_are_symmetric_in_patients():
    r = row(ets(make_history(), 3, log=False), 3)
    for level in (80, 95):
        up, down = r[f"upper_{level}"] - r["point"], r["point"] - r[f"lower_{level}"]
        assert up == pytest.approx(down)


def test_interval_levels():
    # Normal quantiles: 1.96 for 95% and 1.28 for 80%.
    r = row(ets(make_history(), 1), 1)
    ratio = np.log(r["upper_95"] / r["point"]) / np.log(r["upper_80"] / r["point"])
    assert ratio == pytest.approx(1.95996 / 1.28155, rel=1e-4)


def test_interval_matches_the_noise():
    # 2% noise, so the 80% bound is about 1.28 * 2% away. Allow a wide margin.
    r = row(ets(make_history(noise=0.02), 1), 1)
    assert 0.015 < np.log(r["upper_80"] / r["point"]) < 0.040


# --- dropping the COVID months ---
def test_dropped_months_have_no_effect():
    history = make_history()
    small = ets(with_shock(history, 0.5), 12, drop=COVID)
    large = ets(with_shock(history, 0.1), 12, drop=COVID)
    np.testing.assert_allclose(values(small), values(large))


def test_dropping_narrows_the_intervals():
    history = with_shock(make_history())
    kept, dropped = row(ets(history, 1), 1), row(ets(history, 1, drop=COVID), 1)
    kept_width = np.log(kept["upper_80"] / kept["lower_80"])
    dropped_width = np.log(dropped["upper_80"] / dropped["lower_80"])
    assert dropped_width < kept_width / 2


def test_drop_does_nothing_before_the_period():
    history = make_history(end="2019-12")
    np.testing.assert_allclose(
        values(ets(history, 6, drop=COVID)), values(ets(history, 6))
    )


def test_works_from_inside_the_dropped_period():
    out = ets(with_shock(make_history(end="2020-08")), 12, drop=COVID)
    # July 2021 is horizon 11. The model last saw normal demand.
    assert row(out, 11)["point"] == pytest.approx(1100 * 31, rel=0.04)


# --- in general ---
def test_each_region_gets_its_own_model():
    history = make_history()
    both = history.assign(B=make_history(level=50, noise=0.03, seed=2)["A"])
    out = ets(both, 3)
    np.testing.assert_allclose(
        values(out[out["region"] == "A"]), values(ets(history, 3)), rtol=1e-6
    )
    assert row(out, 1, "B")["point"] == pytest.approx(45 * 31, rel=0.05)


def test_works_with_20_months():
    out = ets(make_history(start="2015-06", end="2017-01"), 12)
    assert np.isfinite(values(out)).all()


def test_leaves_the_history_alone():
    history = make_history()
    before = history.copy()
    ets(history, 2, drop=COVID)
    pd.testing.assert_frame_equal(history, before)


def test_runs_in_the_backtest():
    panel = make_history().rename_axis("period").reset_index()
    panel = panel.rename(columns={"A": "y"}).assign(region="A", filled=False)
    out = run_backtest(
        ets, panel, "y", first_origin="2022-09", test_start="2023-01", covid=COVID
    )
    assert len(out) == 6  # 3 + 2 + 1 months left after each origin
