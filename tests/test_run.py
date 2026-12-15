"""Tests for the backtest runner."""

import pandas as pd

from nhs_forecast.evaluation.run import GROUPS, backtest_models
from nhs_forecast.evaluation.score import summarise
from nhs_forecast.models.baselines import seasonal_naive

CFG = {
    "targets": ["y", "z"],
    "horizon_months": 3,
    "backtest": {"first_origin": "2017-01"},
    "test": {"start": "2018-01"},
    "covid_period": ["2020-03", "2021-03"],
}


def make_panel():
    """One region whose two targets rise steadily."""
    periods = pd.period_range("2015-06", "2017-12", freq="M")
    counts = [1000 + 5 * i for i in range(len(periods))]
    return pd.DataFrame(
        {
            "period": periods,
            "region": "A",
            "y": counts,
            "z": [2 * c for c in counts],
            "filled": False,
        }
    )


def test_every_model_is_scored_on_every_target():
    models = {"one": seasonal_naive, "two": seasonal_naive}
    out = backtest_models(models, make_panel(), CFG)
    assert set(zip(out["model"], out["target"], strict=True)) == {
        ("one", "y"),
        ("one", "z"),
        ("two", "y"),
        ("two", "z"),
    }
    assert out["scale"].gt(0).all()
    assert out["horizon"].max() == 3


def test_the_scale_belongs_to_the_target():
    # z is twice y, so errors and scale both double and MASE is the same.
    out = backtest_models({"m": seasonal_naive}, make_panel(), CFG)
    scores = summarise(out, by=GROUPS).set_index(["target", "horizon"])["mase"]
    pd.testing.assert_series_equal(scores["y"], scores["z"])
