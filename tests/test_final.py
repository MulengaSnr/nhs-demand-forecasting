"""Tests for the final test's code, on made-up data only."""

import subprocess

import numpy as np
import pandas as pd
import pytest

from nhs_forecast.config import load_config
from nhs_forecast.evaluation.final import (
    committed_version,
    final_forecasts,
    refuse_second_run,
    verdicts,
)
from nhs_forecast.evaluation.run import build_models

CFG = {
    "targets": ["y", "z"],
    "final_models": {"y": "ets_log_drop", "z": "ets_additive_drop"},
    "horizon_months": 12,
    "covid_period": ["2020-03", "2021-03"],
    "covid_phases": [["2020-03", "2021-03"]],
}


def make_panel(end="2024-12"):
    """One region with a yearly cycle and some noise."""
    periods = pd.period_range("2018-01", end, freq="M")
    cycle = 100 * np.sin(2 * np.pi * periods.month / 12)
    noise = np.random.default_rng(0).normal(0, 20, len(periods))
    y = 3000 + cycle + noise
    return pd.DataFrame(
        {"period": periods, "region": "A", "y": y, "z": 2 * y, "filled": False}
    )


@pytest.fixture(scope="module")
def forecasts():
    return final_forecasts(make_panel(), CFG, "2024-01", "2024-12")


def test_only_the_test_months_are_forecast(forecasts):
    assert forecasts["period"].min() == pd.Period("2024-01", "M")
    assert forecasts["period"].max() == pd.Period("2024-12", "M")
    assert forecasts["origin"].min() == pd.Period("2023-12", "M")
    assert forecasts["origin"].max() == pd.Period("2024-11", "M")
    assert set(forecasts["phase"]) == {"recent"}


def test_each_horizon_has_the_number_of_forecasts_in_the_protocol(forecasts):
    one = forecasts[
        (forecasts["model"] == "seasonal_naive") & (forecasts.target == "y")
    ]
    counts = one["horizon"].value_counts()
    assert counts[[1, 3, 6, 12]].tolist() == [12, 10, 7, 1]


def test_each_target_gets_its_own_model_and_the_baseline(forecasts):
    assert set(zip(forecasts["target"], forecasts["model"], strict=True)) == {
        ("y", "ets_log_drop"),
        ("y", "seasonal_naive"),
        ("z", "ets_additive_drop"),
        ("z", "seasonal_naive"),
    }


def test_forecasts_do_not_use_later_months(forecasts):
    changed = make_panel()
    changed.loc[changed["period"] > "2024-06", ["y", "z"]] *= 3
    out = final_forecasts(changed, CFG, "2024-01", "2024-12")
    early = forecasts["origin"] <= pd.Period("2024-06", "M")
    columns = ["point", "lower_80", "upper_80", "lower_95", "upper_95", "scale"]
    pd.testing.assert_frame_equal(
        out.loc[early, columns], forecasts.loc[early, columns]
    )


def test_a_panel_that_stops_early_is_refused():
    with pytest.raises(ValueError, match="stops before"):
        final_forecasts(make_panel("2024-11"), CFG, "2024-01", "2024-12")


def make_scores(mase=(0.3, 0.4), coverage=(0.8, 0.8)):
    """Scores for one target, where seasonal naive has a MASE of 0.5."""
    rows = []
    for i, horizon in enumerate([3, 6]):
        rows.append(("y", "m", horizon, mase[i], coverage[i]))
        rows.append(("y", "seasonal_naive", horizon, 0.5, 0.99))
    return pd.DataFrame(
        rows, columns=["target", "model", "horizon", "mase", "coverage_80"]
    )


@pytest.mark.parametrize(
    ("mase", "coverage", "beats", "covered"),
    [
        ((0.3, 0.4), (0.80, 0.80), True, True),
        ((0.3, 0.4), (0.75, 0.85), True, True),
        ((0.3, 0.5), (0.80, 0.80), False, True),
        ((0.6, 0.4), (0.80, 0.80), False, True),
        ((0.3, 0.4), (0.74, 0.80), True, False),
        ((0.3, 0.4), (0.80, 0.86), True, False),
    ],
)
def test_the_criterion_needs_accuracy_and_coverage(mase, coverage, beats, covered):
    result = verdicts(make_scores(mase, coverage), {"y": "m"})["y"]
    assert result["beats_seasonal_naive"] is beats
    assert result["coverage_in_range"] is covered
    assert result["meets_criterion"] is (beats and covered)


def test_a_second_run_is_refused(tmp_path):
    refuse_second_run(tmp_path)
    (tmp_path / "final_test_scores.csv").touch()
    with pytest.raises(RuntimeError, match="already been run"):
        refuse_second_run(tmp_path)


def test_uncommitted_changes_are_refused(tmp_path):
    def git(*args):
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
        subprocess.run(["git", *identity, *args], cwd=tmp_path, check=True)

    git("init", "-q")
    (tmp_path / "a.txt").write_text("a")
    git("add", "a.txt")
    git("commit", "-q", "--no-gpg-sign", "-m", "first")
    assert len(committed_version(tmp_path)) == 40
    (tmp_path / "a.txt").write_text("b")
    with pytest.raises(RuntimeError, match="Commit everything"):
        committed_version(tmp_path)


def test_the_configured_models_exist():
    cfg = load_config()
    models = build_models(tuple(cfg["covid_period"]), cfg["covid_phases"])
    assert set(cfg["final_models"]) == set(cfg["targets"])
    assert set(cfg["final_models"].values()) <= set(models)
