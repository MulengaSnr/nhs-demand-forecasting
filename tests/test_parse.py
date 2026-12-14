import pandas as pd
import pytest

from nhs_forecast.data.parse import COLUMNS, read_csv_file, read_xls_file

CSV_NEW = """Period,Org Code,Parent Org,Org name,A&E attendances Type 1,A&E attendances Booked Appointments Type 1,Emergency admissions via A&E - Type 1
MSitAE-NOVEMBER-2026,RQM,NHS ENGLAND LONDON ,Chelsea  And Westminster,20000,500,6000
MSitAE-NOVEMBER-2026,AAH,NHS ENGLAND SOUTH WEST,TETBURY HOSPITAL,0,0,0
MSitAE-NOVEMBER-2026,TOTAL,TOTAL,TOTAL,20000,500,6000
"""

CSV_OLD = "﻿" + CSV_NEW.replace(
    "A&E attendances Type 1,", "Number of A&E attendances Type 1,"
)


@pytest.mark.parametrize("text", [CSV_NEW, CSV_OLD], ids=["2020+", "pre-2020"])
def test_read_csv_drops_total_and_keeps_unbooked(tmp_path, text):
    path = tmp_path / "m.csv"
    path.write_text(text, encoding="utf-8")
    df = read_csv_file(path, "2026-11")
    assert list(df.columns) == COLUMNS
    assert df["org_code"].tolist() == ["RQM", "AAH"]
    assert df["type1_attendances_unbooked"].sum() == 20000  # booked 500 excluded
    assert df.loc[0, "region_published"] == "NHS ENGLAND LONDON"
    assert df.loc[0, "org_name"] == "Chelsea And Westminster"


def test_read_csv_raises_on_unknown_layout(tmp_path):
    path = tmp_path / "m.csv"
    path.write_text("Period,Org Code\nx,y\n")
    with pytest.raises(ValueError, match="missing columns"):
        read_csv_file(path, "2026-11")


def _write_sheet(path, sheet):
    """Mimic the publisher's layout: banner rows, two header rows, England row."""
    width = 9
    banner = [[None] * width for _ in range(14)]
    banner[1][1] = "Title:"
    groups = [
        None,
        None,
        None,
        None,
        "A&E attendances",
        None,
        "A&E attendances > 4 hours",
        "Emergency Admissions",
        None,
    ]
    labels = [
        None,
        "Code",
        "Region",
        "Name",
        "Type 1 Departments - Major A&E",
        "Total attendances",
        "Type 1 Departments - Major A&E",
        "Emergency Admissions via Type 1 A&E",
        "Total Emergency Admissions",
    ]
    england = [None, "-", "-", "England", 1300, 1500, 200, 400, 500]
    rows = [
        [
            None,
            "RF4",
            "London Commissioning Region",
            "Barking",
            1000,
            1100,
            150,
            300,
            380,
        ],
        [
            None,
            "AD913",
            "London Commissioning Region",
            "Beckenham UCC",
            0,
            100,
            0,
            None,
            0,
        ],
        [None, None, None, None, None, None, None, None, None],
        [None, "RJ1", "London Commissioning Region", "Guy's", 300, 300, 50, 100, 120],
    ]
    grid = pd.DataFrame(banner[:-1] + [groups, labels, england, [None] * width, *rows])
    grid.to_excel(path, sheet_name=sheet, header=False, index=False)


def test_read_xls_picks_major_ae_column_and_drops_england_row(tmp_path):
    path = tmp_path / "m.xlsx"
    _write_sheet(path, "A&E Data")
    df = read_xls_file(path, "2016-01")
    assert df["org_code"].tolist() == ["RF4", "AD913", "RJ1"]
    assert df["type1_attendances_unbooked"].sum() == 1300
    assert df["type1_emergency_admissions"].tolist() == [300, 0, 100]
    assert df["region_published"].unique().tolist() == ["LONDON COMMISSIONING REGION"]


def test_read_xls_requires_non_booked_sheet_after_aug_2020(tmp_path):
    path = tmp_path / "m.xlsx"
    _write_sheet(path, "Provider Level Data")
    with pytest.raises(ValueError, match="Non-Booked"):
        read_xls_file(path, "2021-07")
