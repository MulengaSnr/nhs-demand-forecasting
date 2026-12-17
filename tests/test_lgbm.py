"""Tests for the LightGBM model.

The examples table has answers that can be checked by hand. The model itself is
checked by how it behaves.
"""

import lightgbm
import numpy as np
import pandas as pd
import pytest

from nhs_forecast.evaluation.backtest import run_backtest
from nhs_forecast.models.lgbm import FEATURES, build_examples, lgbm

COVID = ("2020-03", "2021-03")
BOUNDS = ["point", "lower_80", "upper_80", "lower_95", "upper_95"]


def counting(start="2021-01", periods=24, **offsets):
    """Series that go up by 1 a month, so each value names its month."""
    months = pd.period_range(start, periods=periods, freq="M")
    offsets = offsets or {"A": 0}
    return pd.DataFrame(
        {name: np.arange(periods, dtype=float) + k for name, k in offsets.items()},
        index=months,
    )


def example(table, origin, horizon, region="A"):
    """One row of the examples table."""
    match = (
        (table["region"] == region)
        & (table["origin"] == pd.Period(origin, "M"))
        & (table["horizon"] == horizon)
    )
    assert match.sum() == 1
    return table[match].iloc[0]


def make_history(start="2015-06", end="2022-12", noise=0.01, seed=0):
    """Four regions of different size, all 10% busier per day in July."""
    months = pd.period_range(start, end, freq="M")
    rng = np.random.default_rng(seed)
    season = 1 - 0.1 * np.cos(2 * np.pi * (months.month - 1) / 12)
    return pd.DataFrame(
        {
            name: level
            * season
            * np.exp(rng.normal(0, noise, len(months)))
            * months.days_in_month
            for name, level in {"D": 8000, "A": 1000, "C": 4000, "B": 2000}.items()
        },
        index=months,
    )


def values(forecasts):
    """Forecast numbers in a fixed order."""
    return forecasts.sort_values(["region", "horizon"])[BOUNDS].to_numpy()


def row(forecasts, horizon, region="A"):
    """One forecast."""
    match = (forecasts["region"] == region) & (forecasts["horizon"] == horizon)
    assert match.sum() == 1
    return forecasts[match].iloc[0]


# --- the examples table ---
def test_features_look_back_from_the_origin():
    # Origin December 2021 is value 11. The 12 months to it average 5.5.
    r = example(build_examples(counting(), 3), "2021-12", 3)
    assert r["level"] == pytest.approx(5.5)
    assert r["latest_0"] == pytest.approx(11 - 5.5)
    assert r["latest_1"] == pytest.approx(10 - 5.5)
    assert r["latest_2"] == pytest.approx(9 - 5.5)
    # Forecast month March 2022 is value 14, and March 2021 is value 2.
    assert r["period"] == pd.Period("2022-03", "M")
    assert r["month"] == 3
    assert r["last_year"] == pytest.approx(2 - 5.5)
    assert r["target"] == pytest.approx(14 - 5.5)


def test_last_year_at_12_months_is_the_origin_itself():
    r = example(build_examples(counting(), 12), "2021-12", 12)
    assert r["last_year"] == pytest.approx(r["latest_0"])


def test_one_row_per_region_origin_and_horizon():
    table = build_examples(counting(A=0, B=100), 3)
    # Origins December 2021 to December 2022: 13 of them.
    assert len(table) == 2 * 13 * 3
    assert not table.duplicated(["region", "origin", "horizon"]).any()
    assert set(FEATURES) <= set(table.columns)
    assert isinstance(table["region"].dtype, pd.CategoricalDtype)


def test_forecasts_to_make_have_no_target():
    table = build_examples(counting(), 3)
    future = table["period"] > pd.Period("2022-12", "M")
    assert future.sum() == 6  # 3 + 2 + 1 from the last three origins
    assert table.loc[future, "target"].isna().all()
    assert table.loc[~future, "target"].notna().all()
    assert table[FEATURES].notna().all().all()


def test_features_never_use_months_after_the_origin():
    series = counting()
    changed = series.copy()
    changed.loc["2022-07":] = 999.0
    origin = pd.Period("2022-06", "M")
    before, after = (
        t[t["origin"] <= origin][[*FEATURES, "level"]].reset_index(drop=True)
        for t in (build_examples(series, 12), build_examples(changed, 12))
    )
    pd.testing.assert_frame_equal(before, after)


def test_regions_are_not_mixed():
    table = build_examples(counting(A=0, B=100), 2)
    a, b = (example(table, "2022-03", 2, region) for region in "AB")
    assert b["level"] - a["level"] == pytest.approx(100)
    assert b["target"] == pytest.approx(a["target"])


def test_gaps_are_skipped_in_the_level_and_kept_in_the_features():
    series = counting()
    series.loc["2021-11"] = np.nan  # value 10
    r = example(build_examples(series, 1), "2021-12", 1)
    assert r["level"] == pytest.approx((sum(range(12)) - 10) / 11)
    assert np.isnan(r["latest_1"])


def test_refuses_more_than_12_months():
    with pytest.raises(ValueError):
        build_examples(counting(), 13)


# --- the model ---
def test_point_follows_the_season_in_every_region():
    out = lgbm(make_history(), 12)
    for region, level in {"A": 1000, "B": 2000, "C": 4000, "D": 8000}.items():
        january, july = row(out, 1, region), row(out, 7, region)
        assert january["point"] == pytest.approx(0.9 * level * 31, rel=0.04)
        assert july["point"] == pytest.approx(1.1 * level * 31, rel=0.04)


def test_point_allows_for_leap_years():
    history = make_history(end="2023-12", noise=0.002)
    february = 1000 * (1 - 0.1 * np.cos(2 * np.pi / 12)) * 29
    assert row(lgbm(history, 2), 2)["point"] == pytest.approx(february, rel=0.015)


def test_intervals_are_symmetric_in_percent():
    r = row(lgbm(make_history(), 3), 3)
    for level in (80, 95):
        up, down = r[f"upper_{level}"] / r["point"], r["point"] / r[f"lower_{level}"]
        assert up == pytest.approx(down)


def test_intervals_have_the_same_percentage_width_in_every_region():
    out = lgbm(make_history(), 4)
    ratios = [row(out, 4, r)["upper_80"] / row(out, 4, r)["point"] for r in "ABCD"]
    assert ratios == pytest.approx([ratios[0]] * 4)


def test_each_horizon_gets_its_own_width():
    # Demand that drifts is harder to predict further ahead.
    history = make_history()
    steps = np.random.default_rng(3).normal(0, 0.04, history.shape)
    out = lgbm(history * np.exp(np.cumsum(steps, axis=0)), 12)
    near, far = (
        np.log(r["upper_80"] / r["point"]) for r in (row(out, 1), row(out, 12))
    )
    assert far > 1.3 * near


def test_intervals_come_from_held_back_months():
    # 3% noise. Misses on months the model has learned from would be far
    # smaller than misses on months it has not seen.
    r = row(lgbm(make_history(noise=0.03), 1), 1)
    half_width = np.log(r["upper_80"] / r["point"])
    assert 0.033 < half_width < 0.080


def test_the_forecast_comes_from_a_refit_on_every_example(monkeypatch):
    rows = []
    train = lightgbm.train

    def spy(params, data, *args, **kwargs):
        rows.append(len(data.get_label() if data.label is None else data.label))
        return train(params, data, *args, **kwargs)

    monkeypatch.setattr(lightgbm, "train", spy)
    history = make_history()
    lgbm(history, 3)
    # 4 regions and 3 horizons. Origins run from May 2016 (the first with 12
    # months) to December 2022, which is 80 of them. The last 3 + 2 + 1 forecast
    # months per region are in the future.
    every = 4 * (80 * 3 - 6)
    # The 12 months held back remove 12 rows per region and horizon.
    assert rows == [every - 4 * 3 * 12, every]


def test_dropped_months_have_no_effect():
    small, large = make_history(), make_history()
    small.loc[COVID[0] : COVID[1]] *= 0.5
    large.loc[COVID[0] : COVID[1]] *= 0.1
    np.testing.assert_allclose(
        values(lgbm(small, 12, drop=COVID)), values(lgbm(large, 12, drop=COVID))
    )


def test_works_in_the_first_month_after_the_dropped_period():
    # Only one of the latest 12 months has data, so the held-back months have to
    # reach back to before COVID.
    out = lgbm(make_history(end="2021-04"), 12, drop=COVID)
    assert np.isfinite(values(out)).all()
    assert row(out, 1)["upper_80"] > row(out, 1)["point"]


def test_gives_the_same_answer_twice():
    history = make_history()
    np.testing.assert_array_equal(values(lgbm(history, 3)), values(lgbm(history, 3)))


def test_leaves_the_history_alone():
    history = make_history()
    before = history.copy()
    lgbm(history, 2, drop=COVID)
    pd.testing.assert_frame_equal(history, before, check_exact=True)


def test_runs_in_the_backtest():
    panel = make_history().rename_axis("period").reset_index()
    panel = panel.melt(id_vars="period", var_name="region", value_name="y")
    out = run_backtest(
        lgbm,
        panel.assign(filled=False),
        "y",
        first_origin="2022-09",
        test_start="2023-01",
        covid=COVID,
    )
    assert len(out) == 4 * 6  # 4 regions, 3 + 2 + 1 months after each origin
