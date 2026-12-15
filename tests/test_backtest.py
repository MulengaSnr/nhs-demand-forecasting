import pandas as pd
import pytest

from nhs_forecast.evaluation.backtest import (
    BOUNDS,
    load_development,
    phase,
    run_backtest,
    to_wide,
)

COVID = ("2020-03", "2021-03")
SETTINGS = {"first_origin": "2017-01", "test_start": "2018-01", "covid": COVID}


def make_panel(start="2015-06", end="2017-12"):
    """Two regions; each count encodes its month, so mix-ups are visible."""
    periods = pd.period_range(start, end, freq="M")
    frames = [
        pd.DataFrame(
            {
                "period": periods,
                "region": region,
                "y": [base + i for i in range(len(periods))],
                "filled": False,
            }
        )
        for region, base in [("A", 1000), ("B", 5000)]
    ]
    return pd.concat(frames, ignore_index=True)


def last_value(history, horizon):
    """Repeat the last month, with fixed intervals."""
    rows = [
        {
            "region": region,
            "horizon": h,
            "point": value,
            "lower_80": value - 10,
            "upper_80": value + 10,
            "lower_95": value - 20,
            "upper_95": value + 20,
        }
        for region, value in history.iloc[-1].items()
        for h in range(1, horizon + 1)
    ]
    return pd.DataFrame(rows)


def test_model_never_sees_beyond_the_origin():
    seen = []

    def spy(history, horizon):
        seen.append((history.index.min(), history.index.max(), len(history)))
        return last_value(history, horizon)

    run_backtest(spy, make_panel(), "y", **SETTINGS)
    expected = pd.period_range("2017-01", "2017-11", freq="M")
    assert [end for _, end, _ in seen] == list(expected)
    assert {start for start, _, _ in seen} == {pd.Period("2015-06", "M")}
    assert [n for _, _, n in seen] == list(range(20, 31))  # grows by one month


def test_forecasts_are_matched_to_the_right_actuals():
    out = run_backtest(last_value, make_panel(), "y", **SETTINGS)
    # Counts rise by 1 a month, so repeating the last value misses by the horizon.
    assert (out["actual"] - out["point"] == out["horizon"]).all()
    assert (
        out["period"]
        == [o + h for o, h in zip(out["origin"], out["horizon"], strict=True)]
    ).all()


def test_forecasts_beyond_the_data_are_dropped():
    out = run_backtest(last_value, make_panel(), "y", **SETTINGS)
    assert out["period"].max() == pd.Period("2017-12", "M")
    assert out["actual"].notna().all()
    per_horizon = out[out["region"] == "A"].groupby("horizon").size()
    assert per_horizon.to_dict() == {h: 12 - h for h in range(1, 12)}


def test_test_months_are_refused():
    with pytest.raises(ValueError, match="test months"):
        run_backtest(last_value, make_panel(end="2018-01"), "y", **SETTINGS)


def test_load_development_drops_test_months(tmp_path):
    path = tmp_path / "panel.csv"
    make_panel(end="2018-06").to_csv(path, index=False)
    assert load_development(path, "2018-01")["period"].max() == pd.Period("2017-12")


def test_a_model_cannot_change_the_data_for_later_origins():
    def vandal(history, horizon):
        forecasts = last_value(history, horizon)
        history.loc[:, :] = 0
        return forecasts

    out = run_backtest(vandal, make_panel(), "y", **SETTINGS)
    assert (out["point"] > 0).all()


def _without_last_row(f):
    return f.iloc[:-1]


def _duplicated(f):
    return pd.concat([f, f.iloc[:1]])


def _missing_value(f):
    return f.assign(point=f["point"].where(f["horizon"] > 1))


def _crossed(f):
    return f.assign(lower_80=f["lower_95"] - 1)


def _no_upper(f):
    return f.drop(columns="upper_95")


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (_without_last_row, "one forecast per region"),
        (_duplicated, "one forecast per region"),
        (_missing_value, "missing values"),
        (_crossed, "ordered"),
        (_no_upper, "lack columns"),
    ],
)
def test_bad_forecasts_are_refused(damage, message):
    def model(history, horizon):
        return damage(last_value(history, horizon))

    with pytest.raises(ValueError, match=message):
        run_backtest(model, make_panel(), "y", **SETTINGS)


@pytest.mark.parametrize(
    ("origin", "period", "expected"),
    [
        ("2019-06", "2020-02", "before_covid"),
        ("2020-02", "2020-03", "covid_target"),
        ("2020-03", "2020-04", "covid_origin"),
        ("2021-03", "2022-01", "covid_origin"),
        ("2021-04", "2021-05", "recovery"),
        ("2021-04", "2022-03", "recovery"),
        ("2022-02", "2022-03", "recovery"),
        ("2021-04", "2022-04", "recent"),
        ("2024-01", "2024-02", "recent"),
    ],
)
def test_phase(origin, period, expected):
    assert phase(pd.Period(origin, "M"), pd.Period(period, "M"), COVID) == expected


def test_filled_actuals_are_marked():
    panel = make_panel()
    estimated = (panel["region"] == "A") & (panel["period"] == pd.Period("2017-05"))
    panel["filled"] = estimated
    out = run_backtest(last_value, panel, "y", **SETTINGS)
    marked = out[out["filled"]]
    assert set(zip(marked["region"], marked["period"].astype(str), strict=True)) == {
        ("A", "2017-05")
    }
    assert len(marked) == 4  # origins January to April


def test_gaps_in_the_panel_are_refused():
    panel = make_panel()
    with pytest.raises(ValueError, match="missing months"):
        to_wide(panel[panel["period"] != pd.Period("2016-03")], "y")


def test_bounds_names():
    assert BOUNDS == ["lower_80", "upper_80", "lower_95", "upper_95"]
