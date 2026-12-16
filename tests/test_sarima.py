"""Tests for SARIMA. They check behaviour, since the fit has no hand-made answer."""

import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.statespace.sarimax import SARIMAX

from nhs_forecast.evaluation.backtest import run_backtest
from nhs_forecast.models.sarima import fit_model, sarima

COVID = ("2020-03", "2021-03")
PHASES = [("2020-03", "2020-06"), ("2020-07", "2020-10"), ("2020-11", "2021-03")]
BOUNDS = ["point", "lower_80", "upper_80", "lower_95", "upper_95"]

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def make_history(start="2016-01", end="2022-12", level=1000.0, noise=0.01, seed=0):
    """Monthly counts: 10% busier per day in July, 10% quieter in January."""
    months = pd.period_range(start, end, freq="M")
    rng = np.random.default_rng(seed)
    season = 1 - 0.1 * np.cos(2 * np.pi * (months.month - 1) / 12)
    rate = level * season * np.exp(rng.normal(0, noise, len(months)))
    return pd.DataFrame({"A": rate * months.days_in_month}, index=months)


def with_phases(history, sizes):
    """Multiply the months of each COVID phase by its size."""
    out = history.copy()
    for (first, last), size in zip(PHASES, sizes, strict=True):
        out.loc[first:last] *= size
    return out


def values(forecasts):
    """Forecast numbers in a fixed order."""
    return forecasts.sort_values(["region", "horizon"])[BOUNDS].to_numpy()


def row(forecasts, horizon, region="A"):
    """One forecast."""
    match = (forecasts["region"] == region) & (forecasts["horizon"] == horizon)
    assert match.sum() == 1
    return forecasts[match].iloc[0]


def width(forecast):
    """Width of the 80% interval on the log scale."""
    return np.log(forecast["upper_80"] / forecast["lower_80"])


# --- the point forecast ---
@pytest.mark.parametrize("order", [(1, 0, 0), (0, 1, 1)])
def test_point_follows_the_season(order):
    out = sarima(make_history(), 12, order=order)
    assert row(out, 1)["point"] == pytest.approx(900 * 31, rel=0.03)  # January
    assert row(out, 7)["point"] == pytest.approx(1100 * 31, rel=0.03)  # July


def test_point_allows_for_leap_years():
    out = sarima(make_history(end="2023-12", noise=0.002), 2)
    february = 1 - 0.1 * np.cos(2 * np.pi / 12)
    assert row(out, 2)["point"] == pytest.approx(1000 * february * 29, rel=0.01)


# --- the intervals ---
def test_intervals_are_symmetric_in_percent():
    r = row(sarima(make_history(), 3), 3)
    for level in (80, 95):
        up, down = r[f"upper_{level}"] / r["point"], r["point"] / r[f"lower_{level}"]
        assert up == pytest.approx(down)


def test_interval_levels():
    # Normal quantiles: 1.96 for 95% and 1.28 for 80%.
    r = row(sarima(make_history(), 1), 1)
    ratio = np.log(r["upper_95"] / r["point"]) / np.log(r["upper_80"] / r["point"])
    assert ratio == pytest.approx(1.95996 / 1.28155, rel=1e-4)


def test_the_order_is_used():
    # Demand that drifts. With a 1-month difference the model expects the drift
    # to continue, so its intervals widen much more over a year.
    history = make_history()
    steps = np.random.default_rng(3).normal(0, 0.03, len(history))
    history["A"] *= np.exp(np.cumsum(steps))
    drifting = sarima(history, 12, order=(0, 1, 1))
    steady = sarima(history, 12, order=(0, 0, 1))
    growth = [width(row(f, 12)) / width(row(f, 1)) for f in (drifting, steady)]
    assert growth[0] > 1.5 * growth[1]


# --- dropping the COVID months ---
def test_dropped_months_have_no_effect():
    history = make_history()
    small = sarima(with_phases(history, [0.5] * 3), 12, drop=COVID)
    large = sarima(with_phases(history, [0.1] * 3), 12, drop=COVID)
    np.testing.assert_allclose(values(small), values(large))


# --- the COVID dummies ---
def test_dummies_absorb_a_different_shock_in_each_phase():
    history = with_phases(make_history(), [0.4, 0.8, 0.6])
    plain, dummies = sarima(history, 1), sarima(history, 1, phases=PHASES)
    assert width(row(dummies, 1)) < width(row(plain, 1)) / 2
    assert row(dummies, 1)["point"] == pytest.approx(900 * 31, rel=0.03)


def test_the_size_of_the_shock_does_not_matter_with_dummies():
    history = make_history()
    small = sarima(with_phases(history, [0.9, 0.9, 0.9]), 12, phases=PHASES)
    large = sarima(with_phases(history, [0.4, 0.8, 0.6]), 12, phases=PHASES)
    np.testing.assert_allclose(values(small), values(large), rtol=0.01)


def test_the_effect_ends_when_the_forecast_starts():
    # Made in May 2020, in the first wave, which halved demand. The forecasts
    # for June and July assume normal demand: no peeking at the phase's end.
    history = with_phases(make_history(end="2020-05"), [0.5, 1, 1])
    out = sarima(history, 2, phases=PHASES)
    assert row(out, 1)["point"] == pytest.approx(1087 * 30, rel=0.05)
    assert row(out, 2)["point"] == pytest.approx(1100 * 31, rel=0.05)


def test_phases_do_nothing_before_they_start():
    history = make_history(end="2019-12")
    np.testing.assert_allclose(
        values(sarima(history, 6, phases=PHASES)), values(sarima(history, 6))
    )


# --- the fit ---
def test_a_search_that_stops_early_is_continued():
    series = np.log(make_history()["A"])
    model = SARIMAX(series, order=(0, 1, 1), seasonal_order=(0, 1, 1, 12))
    full = model.fit(disp=False, maxiter=500)
    early = model.fit(disp=False, maxiter=1)
    assert early.llf < full.llf - 0.1
    assert fit_model(model, maxiter=1).llf > full.llf - 0.01


# --- in general ---
def test_refuses_drop_and_phases_together():
    with pytest.raises(ValueError):
        sarima(make_history(), 1, drop=COVID, phases=PHASES)


def test_each_region_gets_its_own_model():
    history = make_history()
    both = history.assign(B=make_history(level=50, noise=0.03, seed=2)["A"])
    out = sarima(both, 3)
    np.testing.assert_allclose(
        values(out[out["region"] == "A"]), values(sarima(history, 3)), rtol=1e-6
    )
    assert row(out, 1, "B")["point"] == pytest.approx(45 * 31, rel=0.08)


@pytest.mark.parametrize("order", [(1, 0, 0), (0, 1, 1)])
def test_works_with_20_months(order):
    out = sarima(make_history(start="2015-06", end="2017-01"), 12, order=order)
    assert np.isfinite(values(out)).all()


def test_leaves_the_history_alone():
    history = make_history()
    before = history.copy()
    sarima(history, 2, drop=COVID)
    sarima(history, 2, phases=PHASES)
    pd.testing.assert_frame_equal(history, before)


def test_runs_in_the_backtest():
    panel = make_history().rename_axis("period").reset_index()
    panel = panel.rename(columns={"A": "y"}).assign(region="A", filled=False)
    out = run_backtest(
        sarima, panel, "y", first_origin="2022-09", test_start="2023-01", covid=COVID
    )
    assert len(out) == 6  # 3 + 2 + 1 months left after each origin
