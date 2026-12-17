"""Tests for the app and the forecasts it shows."""

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from nhs_forecast.config import PROJECT_ROOT, load_config
from nhs_forecast.forecast import APP_DATA, next_year

APP = str(PROJECT_ROOT / "app" / "streamlit_app.py")
CFG = load_config()


def saved(name):
    data = pd.read_csv(APP_DATA / name)
    data["period"] = pd.PeriodIndex(data["period"], freq="M")
    return data


def open_app(region="ENGLAND", target=CFG["targets"][0], show="Average per day"):
    app = AppTest.from_file(APP, default_timeout=60).run()
    app.selectbox[0].set_value(region)
    app.selectbox[1].set_value(target)
    app.selectbox[2].set_value(show)
    return app.run()


def test_saved_forecasts_follow_the_saved_history():
    forecasts, last = saved("forecast.csv"), saved("history.csv")["period"].max()
    assert last == pd.Period(CFG["data"]["end"], "M")
    assert (forecasts["period"] == [last + h for h in forecasts["horizon"]]).all()
    assert len(forecasts) == 2 * 8 * 12


@pytest.mark.parametrize("target", CFG["targets"])
def test_every_area_opens_without_errors(target):
    app = open_app(target=target)
    for region in saved("history.csv")["region"].unique():
        app.selectbox[0].set_value(region).run()
        assert not app.exception
        assert len(app.metric) == 3


@pytest.mark.parametrize("history", ["5 years", "Since 2015"])
def test_longer_histories_open(history):
    app = open_app()
    app.selectbox[3].set_value(history).run()
    assert not app.exception


def test_headline_numbers_match_the_saved_forecast():
    forecasts = saved("forecast.csv")
    row = forecasts[
        (forecasts["region"] == "LONDON")
        & (forecasts["target"] == CFG["targets"][1])
        & (forecasts["horizon"] == 3)
    ].iloc[0]
    monthly = open_app("LONDON", CFG["targets"][1], "Monthly total")
    assert monthly.metric[1].value == f"{row['point']:,.0f}"
    daily = open_app("LONDON", CFG["targets"][1])
    per_day = row["point"] / row["period"].days_in_month
    assert daily.metric[1].value == f"{per_day:,.0f}"


def test_low_recent_forecasts_are_flagged():
    attendances, admissions = CFG["targets"]
    assert "ran low" in open_app("ENGLAND", attendances).warning[0].value
    assert not open_app("ENGLAND", admissions).warning


def test_the_app_uses_the_tested_models():
    text = (PROJECT_ROOT / "app" / "streamlit_app.py").read_text()
    for name in CFG["final_models"].values():
        assert f'"{name}"' in text


def test_next_year_starts_after_the_last_month():
    periods = pd.period_range("2018-01", "2024-06", freq="M")
    noise = np.random.default_rng(0).normal(0, 20, len(periods))
    y = 3000 + 100 * np.sin(2 * np.pi * periods.month / 12) + noise
    panel = pd.DataFrame({"period": periods, "region": "A", "y": y})
    cfg = {**CFG, "final_models": {"y": "ets_log_drop"}}
    out = next_year(panel, cfg)
    assert out["period"].tolist() == list(
        pd.period_range("2024-07", "2025-06", freq="M")
    )
