"""Tests for the baselines. The numbers are small enough to check by hand."""

import math

import pandas as pd
import pytest

from nhs_forecast.evaluation.backtest import FORECAST_COLUMNS, run_backtest
from nhs_forecast.models.baselines import seasonal_naive


def per_day(start, end, rates):
    """Monthly counts from a patients-per-day figure for each region and year."""
    months = pd.period_range(start, end, freq="M")
    return pd.DataFrame(
        {
            region: [by_year[m.year] * m.days_in_month for m in months]
            for region, by_year in rates.items()
        },
        index=months,
    )


def pick(forecasts, region, horizon):
    """One forecast as a row."""
    match = (forecasts["region"] == region) & (forecasts["horizon"] == horizon)
    assert match.sum() == 1
    return forecasts[match].iloc[0]


# --- the point forecast ---
def test_point_is_the_same_month_last_year():
    months = pd.period_range("2021-01", "2022-09", freq="M")
    history = pd.DataFrame({"A": [1000 + i for i in range(21)]}, index=months)
    forecasts = seasonal_naive(history, 12)
    # Horizon 1 is October 2022, so it repeats October 2021, the 10th value.
    assert pick(forecasts, "A", 1)["point"] == pytest.approx(1009)
    # Horizon 12 is September 2023, so it repeats September 2022, the last.
    assert pick(forecasts, "A", 12)["point"] == pytest.approx(1020)


def test_point_allows_for_leap_years():
    # 100 a day: February has 2,800 in 2023, so expect 2,900 in 2024.
    history = per_day("2022-01", "2023-12", {"A": {2022: 100, 2023: 100}})
    assert pick(seasonal_naive(history, 12), "A", 2)["point"] == pytest.approx(2900)


# --- the intervals ---
def test_interval_width_comes_from_past_misses():
    # Every month of 2022 was 10% above 2021, so s = log(1.1).
    history = per_day("2021-01", "2022-12", {"A": {2021: 100, 2022: 110}})
    row = pick(seasonal_naive(history, 12), "A", 1)
    s = math.log(1.1)
    assert row["point"] == pytest.approx(3410)
    assert row["lower_80"] == pytest.approx(3410 * math.exp(-1.28155 * s), rel=1e-5)
    assert row["upper_80"] == pytest.approx(3410 * math.exp(1.28155 * s), rel=1e-5)
    assert row["lower_95"] == pytest.approx(3410 * math.exp(-1.95996 * s), rel=1e-5)
    assert row["upper_95"] == pytest.approx(3410 * math.exp(1.95996 * s), rel=1e-5)


def test_interval_averages_the_squared_misses():
    # Up 10%, then flat: s = sqrt((log(1.1)^2 + 0) / 2).
    rates = {"A": {2021: 100, 2022: 110, 2023: 110}}
    row = pick(seasonal_naive(per_day("2021-01", "2023-12", rates), 12), "A", 1)
    s = math.log(1.1) / math.sqrt(2)
    assert row["upper_80"] / row["point"] == pytest.approx(
        math.exp(1.28155 * s), rel=1e-5
    )


def test_interval_ignores_month_length():
    # Steady per day across a leap year, so there were no misses at all.
    history = per_day("2019-01", "2020-12", {"A": {2019: 100, 2020: 100}})
    row = pick(seasonal_naive(history, 12), "A", 2)
    assert row["lower_95"] == pytest.approx(row["point"])
    assert row["upper_95"] == pytest.approx(row["point"])


def test_interval_is_as_wide_at_horizon_12_as_at_1():
    history = per_day("2021-01", "2022-12", {"A": {2021: 100, 2022: 110}})
    forecasts = seasonal_naive(history, 12)
    first, last = pick(forecasts, "A", 1), pick(forecasts, "A", 12)
    for bound in ("upper_80", "upper_95"):
        assert last[bound] / last["point"] == pytest.approx(
            first[bound] / first["point"]
        )


def test_each_region_gets_its_own_width():
    rates = {"A": {2021: 100, 2022: 101}, "B": {2021: 100, 2022: 120}}
    forecasts = seasonal_naive(per_day("2021-01", "2022-12", rates), 12)
    a, b = pick(forecasts, "A", 1), pick(forecasts, "B", 1)
    assert a["upper_80"] / a["point"] < b["upper_80"] / b["point"]


# --- limits ---
def test_refuses_a_horizon_beyond_one_season():
    history = per_day("2021-01", "2022-12", {"A": {2021: 100, 2022: 110}})
    with pytest.raises(ValueError):
        seasonal_naive(history, 13)


def test_refuses_a_history_with_no_past_misses():
    with pytest.raises(ValueError):
        seasonal_naive(per_day("2021-01", "2021-12", {"A": {2021: 100}}), 12)


def test_leaves_the_history_alone():
    history = per_day("2021-01", "2022-12", {"A": {2021: 100, 2022: 110}})
    before = history.copy()
    seasonal_naive(history, 12)
    pd.testing.assert_frame_equal(history, before)


# --- in the harness ---
def test_runs_in_the_backtest():
    rates = {"A": {2021: 100, 2022: 110, 2023: 105}, "B": {2021: 9, 2022: 8, 2023: 8}}
    wide = per_day("2021-01", "2023-12", rates)
    panel = wide.rename_axis("period").reset_index()
    panel = panel.melt(id_vars="period", var_name="region", value_name="y")
    results = run_backtest(
        seasonal_naive,
        panel.assign(filled=False),
        "y",
        first_origin="2022-06",
        test_start="2024-01",
        covid=("2020-03", "2021-03"),
    )
    assert set(FORECAST_COLUMNS) <= set(results.columns)
    assert set(results["region"]) == {"A", "B"}
