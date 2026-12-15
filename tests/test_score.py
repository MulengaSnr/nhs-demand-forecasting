"""Scoring tables. These pass once the functions in metrics.py are written."""

import pandas as pd
import pytest

from nhs_forecast.evaluation.score import add_scale, summarise


def make_results():
    """Two normal forecasts, one COVID forecast and one with a filled actual."""
    return pd.DataFrame(
        {
            "target": "y",
            "region": "A",
            "origin": pd.PeriodIndex(["2017-06"] * 4, freq="M"),
            "horizon": [1, 1, 1, 1],
            "point": [110, 80, 100, 0],
            "lower_80": 90,
            "upper_80": 105,
            "lower_95": 80,
            "upper_95": 120,
            "actual": [100, 110, 100, 100],
            "filled": [False, False, False, True],
            "phase": ["normal", "normal", "covid_origin", "normal"],
            "scale": [10.0, 20.0, 10.0, 10.0],
        }
    )


def test_summarise_separates_phases_and_skips_filled_actuals():
    out = summarise(make_results()).set_index("phase")
    assert out["forecasts"].to_dict() == {"covid_origin": 1, "normal": 2}
    # Errors 10/10 and 30/20.
    assert out.loc["normal", "mase"] == pytest.approx(1.25)
    assert out.loc["normal", "coverage_80"] == pytest.approx(0.5)
    assert out.loc["normal", "coverage_95"] == pytest.approx(1)
    # 15/10, and (15 + 10 * 5)/20.
    assert out.loc["normal", "interval_score_80"] == pytest.approx(2.375)


def test_scale_uses_only_months_up_to_the_origin():
    periods = pd.period_range("2015-06", periods=36, freq="M")
    # Flat, then +6 in year 2, then a jump that the first origin must not see.
    values = [100] * 12 + [106] * 12 + [1000] * 12
    panel = pd.DataFrame({"period": periods, "region": "A", "y": values})
    results = pd.DataFrame({"region": "A", "origin": [periods[23], periods[35]]})
    out = add_scale(results, panel, "y").set_index("origin")["scale"]
    assert out[periods[23]] == pytest.approx(6)
    assert out[periods[35]] == pytest.approx((6 + 894) / 2)
