import pandas as pd
import pytest

from nhs_forecast.data.build import ENGLAND, build_panel
from nhs_forecast.data.regions import (
    UNMAPPED,
    assign_regions,
    current_region,
)


def _providers(rows):
    cols = [
        "period",
        "org_code",
        "region_published",
        "type1_attendances_unbooked",
        "type1_emergency_admissions",
    ]
    return pd.DataFrame(rows, columns=cols)


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("NHS ENGLAND NORTH WEST", "NORTH WEST"),
        ("NHS ENGLAND NORTH WEST (GREATER MANCHESTER)", "NORTH WEST"),
        ("NHS ENGLAND NORTH (GREATER MANCHESTER)", None),
        ("NHS ENGLAND MIDLANDS AND EAST (EAST)", None),
        ("LONDON COMMISSIONING REGION", None),
    ],
)
def test_current_region(label, expected):
    assert current_region(label) == expected


def test_assign_regions_uses_latest_label_then_successor():
    df = _providers(
        [
            ("2016-01", "RW3", "NORTH OF ENGLAND COMMISSIONING REGION", 10, 1),
            ("2016-01", "R0A", "NORTH OF ENGLAND COMMISSIONING REGION", 20, 2),
            ("2021-01", "R0A", "NHS ENGLAND NORTH WEST", 30, 3),
            ("2016-01", "XYZ", "SOUTH OF ENGLAND COMMISSIONING REGION", 0, 0),
        ]
    )
    out = assign_regions(df, {"RW3": "R0A"})
    assert out["region"].tolist() == ["NORTH WEST"] * 3 + [UNMAPPED]


def test_build_panel_sums_regions_and_england():
    df = _providers(
        [
            ("2021-01", "A", "", 10, 1),
            ("2021-01", "B", "", 5, 2),
            ("2021-01", "C", "", 0, 0),
        ]
    ).assign(region=["LONDON", "LONDON", UNMAPPED])
    panel = build_panel(df).set_index("region")
    assert panel.loc["LONDON", "type1_attendances_unbooked"] == 15
    assert panel.loc[ENGLAND, "type1_emergency_admissions"] == 3


def test_build_panel_refuses_unmapped_activity():
    df = _providers([("2021-01", "A", "", 10, 1), ("2021-01", "B", "", 10, 0)]).assign(
        region=["LONDON", UNMAPPED]
    )
    with pytest.raises(ValueError, match="tolerance"):
        build_panel(df)
