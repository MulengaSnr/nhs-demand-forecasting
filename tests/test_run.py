"""Tests for the backtest runner."""

from functools import partial

import pandas as pd
import pytest

from nhs_forecast.config import load_config
from nhs_forecast.evaluation.run import (
    GROUPS,
    backtest_models,
    build_models,
    reuse_saved,
)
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
    assert len(models) == 12
    for name, model in models.items():
        settings = getattr(model, "keywords", {})
        assert settings.get("drop") == (covid if name.endswith("_drop") else None)
        wanted = phases if name.endswith("_dummies") else None
        assert settings.get("phases") == wanted


def test_a_model_can_start_later():
    later = {"first_origin": "2017-01", "later_first_origin": {"two": "2017-06"}}
    models = {"one": seasonal_naive, "two": seasonal_naive}
    out = backtest_models(models, make_panel(), {**CFG, "backtest": later})
    starts = out.groupby("model")["origin"].min().astype(str)
    assert starts.to_dict() == {"one": "2017-01", "two": "2017-06"}


def test_models_that_start_later_exist():
    cfg = load_config()
    models = build_models(tuple(cfg["covid_period"]), cfg["covid_phases"])
    assert set(cfg["backtest"]["later_first_origin"]) <= set(models)


def test_saved_forecasts_are_reused_exactly(tmp_path):
    models = {"one": seasonal_naive, "two": partial(seasonal_naive, season=6)}
    out = backtest_models(models, make_panel(), CFG)
    out.to_csv(tmp_path / "f.csv", index=False)
    saved = reuse_saved(tmp_path / "f.csv", ["two"], make_panel(), CFG["targets"])
    wanted = out[out["model"] == "two"]
    pd.testing.assert_frame_equal(
        saved.reset_index(drop=True), wanted.reset_index(drop=True), check_exact=True
    )


def test_a_model_without_saved_forecasts_is_refused(tmp_path):
    out = backtest_models({"one": seasonal_naive}, make_panel(), CFG)
    out[out["target"] == "y"].to_csv(tmp_path / "f.csv", index=False)
    with pytest.raises(ValueError, match="No saved forecasts"):
        reuse_saved(tmp_path / "f.csv", ["one"], make_panel(), CFG["targets"])


@pytest.mark.parametrize("change", ["a later value", "a new month"])
def test_forecasts_saved_from_other_data_are_refused(tmp_path, change):
    out = backtest_models({"one": seasonal_naive}, make_panel(), CFG)
    out.to_csv(tmp_path / "f.csv", index=False)
    panel = make_panel()
    if change == "a later value":
        panel.loc[panel.index[-1], "z"] += 1
    else:
        panel = pd.concat(
            [panel, panel.tail(1).assign(period=panel["period"].max() + 1)]
        )
    with pytest.raises(ValueError, match="data changed"):
        reuse_saved(tmp_path / "f.csv", ["one"], panel, CFG["targets"])


def test_configured_phases_fill_the_covid_period():
    cfg = load_config()
    start, end = cfg["covid_period"]
    months = [
        month
        for first, last in cfg["covid_phases"]
        for month in pd.period_range(first, last, freq="M")
    ]
    assert months == list(pd.period_range(start, end, freq="M"))
