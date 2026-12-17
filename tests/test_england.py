"""Tests for the two ways of forecasting England."""

import pandas as pd
import pytest

from nhs_forecast.evaluation.england import add_up_regions, compare_england


def make_forecasts():
    """One model, two regions and England, at two horizons."""
    rows = []
    # region, point, 80% limits, 95% limits, actual, scale
    areas = [
        ("A", 100, 90, 115, 80, 130, 104, 10),
        ("B", 200, 170, 220, 150, 260, 206, 20),
        ("ENGLAND", 290, 280, 300, 270, 320, 310, 25),
    ]
    for horizon in [1, 2]:
        for area, point, lo80, up80, lo95, up95, actual, scale in areas:
            rows.append(
                {
                    "target": "y",
                    "region": area,
                    "origin": pd.Period("2023-01", "M"),
                    "horizon": horizon,
                    "period": pd.Period("2023-01", "M") + horizon,
                    "point": point * horizon,
                    "lower_80": lo80 * horizon,
                    "upper_80": up80 * horizon,
                    "lower_95": lo95 * horizon,
                    "upper_95": up95 * horizon,
                    "actual": actual * horizon,
                    "filled": False,
                    "phase": "recent",
                    "scale": scale,
                    "model": "m",
                }
            )
    return pd.DataFrame(rows)


def test_forecasts_and_limits_are_added_up():
    out = add_up_regions(make_forecasts()).set_index("horizon")
    columns = ["point", "lower_80", "upper_80", "lower_95", "upper_95"]
    assert out.loc[1, columns].tolist() == [300, 260, 335, 230, 390]
    assert out.loc[2, columns].tolist() == [600, 520, 670, 460, 780]


def test_actual_and_scale_are_englands_own():
    out = add_up_regions(make_forecasts())
    assert set(out["region"]) == {"ENGLAND"}
    assert out["actual"].tolist() == [310, 620]
    assert out["scale"].tolist() == [25, 25]


def test_the_order_of_rows_does_not_matter():
    shuffled = make_forecasts().sample(frac=1, random_state=1)
    out = add_up_regions(shuffled).sort_values("horizon", ignore_index=True)
    pd.testing.assert_frame_equal(out, add_up_regions(make_forecasts()))


def test_models_and_targets_are_kept_apart():
    one = make_forecasts()
    other = one.assign(model="n")
    other["point"] *= 10
    target = one.assign(target="z")
    out = add_up_regions(pd.concat([one, other, target], ignore_index=True))
    points = out[out["horizon"] == 1].set_index(["model", "target"])["point"]
    assert points.to_dict() == {("m", "y"): 300, ("n", "y"): 3000, ("m", "z"): 300}


@pytest.mark.parametrize("area", ["A", "ENGLAND"])
def test_a_missing_area_is_refused(area):
    forecasts = make_forecasts()
    gap = (forecasts["region"] == area) & (forecasts["horizon"] == 2)
    with pytest.raises(ValueError, match="all of its regions"):
        add_up_regions(forecasts[~gap])


def test_regions_that_do_not_add_up_are_refused():
    forecasts = make_forecasts()
    forecasts.loc[0, "actual"] += 1
    with pytest.raises(ValueError, match="do not add up"):
        add_up_regions(forecasts)


def test_both_methods_are_scored_on_the_same_months():
    scores = compare_england(make_forecasts())
    first = scores[scores["horizon"] == 1].set_index("method")
    assert first["forecasts"].to_dict() == {"direct": 1, "sum_of_regions": 1}
    assert first["mase"].to_dict() == pytest.approx(
        {"direct": 20 / 25, "sum_of_regions": 10 / 25}
    )
    # 310 is above the direct 80% range (280 to 300), but inside 260 to 335.
    assert first["coverage_80"].to_dict() == {"direct": 0, "sum_of_regions": 1}


def test_estimated_months_are_not_scored():
    forecasts = make_forecasts()
    england = (forecasts["region"] == "ENGLAND") & (forecasts["horizon"] == 1)
    forecasts.loc[england, "filled"] = True
    assert set(compare_england(forecasts)["horizon"]) == {2}
