"""Tests for the backtest runner."""

from functools import partial

import pandas as pd

from nhs_forecast.config import load_config
from nhs_forecast.evaluation.run import GROUPS, backtest_models, build_models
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


def test_results_do_not_depend_on_the_number_of_workers():
    models = {"one": seasonal_naive, "two": partial(seasonal_naive, season=6)}
    alone = backtest_models(models, make_panel(), CFG)
    shared = backtest_models(models, make_panel(), CFG, workers=2)
    pd.testing.assert_frame_equal(alone, shared)


def test_models_use_the_covid_settings():
    covid = ("2020-03", "2021-03")
    phases = [("2020-03", "2020-06"), ("2020-07", "2021-03")]
    models = build_models(covid, phases)
    assert len(models) == 11
    for name, model in models.items():
        settings = getattr(model, "keywords", {})
        assert settings.get("drop") == (covid if name.endswith("_drop") else None)
        wanted = phases if name.endswith("_dummies") else None
        assert settings.get("phases") == wanted


def test_configured_phases_fill_the_covid_period():
    cfg = load_config()
    start, end = cfg["covid_period"]
    months = [
        month
        for first, last in cfg["covid_phases"]
        for month in pd.period_range(first, last, freq="M")
    ]
    assert months == list(pd.period_range(start, end, freq="M"))
