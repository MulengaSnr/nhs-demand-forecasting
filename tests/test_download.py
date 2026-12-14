import pytest

from nhs_forecast.data.download import (
    FileLink,
    find_year_pages,
    local_name,
    parse_file_links,
    select_files,
)

BASE = "https://www.england.nhs.uk/statistics/statistical-work-areas/ae-waiting-times-and-activity/"
UPLOADS = "https://www.england.nhs.uk/statistics/wp-content/uploads/sites/2/"

INDEX_HTML = f"""
<a href="{BASE}ae-attendances-and-emergency-admissions-2025-26/">2025-26</a>
<a href="{BASE}statistical-work-areasae-waiting-times-and-activityae-attendances-and-emergency-admissions-2016-17/">2016-17</a>
<a href="{BASE}weekly-ae-sitreps-2014-15/">Weekly 2014-15</a>
<a href="{BASE}data-quality/">Data quality</a>
"""

YEAR_HTML = f"""
<a href="{UPLOADS}2026/12/November-26-AE-by-provider-Lx3n7.xls">Monthly A&amp;E November 2026 (XLS, 421KB)</a>
<a href="{UPLOADS}2026/12/November-2026-CSV-Y76asW.csv">Monthly A&amp;E November 2026 (CSV, 28KB)</a>
<a href="{UPLOADS}2026/12/ECDS_Activity_Nov_2026.xlsx">ECDS Activity Provisional November 2026 (XLS)</a>
<a href="{UPLOADS}2026/11/Q2.xls">2026-27 Quarter 2: -3 Months to September (XLS)</a>
<a href="{UPLOADS}2026/11/October-26-AE-by-provider-00Qp3.xls">Monthly A&amp;E October 2026 (Revised 12.11.26) (XLS, 421KB)</a>
<a href="{UPLOADS}2026/11/System-Mapping-Oct-26.xls">System Mapping File (XLS, 72KB)</a>
"""


def test_find_year_pages_skips_weekly_and_other_pages():
    pages = find_year_pages(INDEX_HTML)
    assert len(pages) == 2
    assert all("admissions-20" in p for p in pages)


def test_parse_file_links_keeps_only_monthly_files():
    links = parse_file_links(YEAR_HTML)
    assert [(lk.period, lk.fmt) for lk in links] == [
        ("2026-11", "xls"),
        ("2026-11", "csv"),
        ("2026-10", "xls"),
    ]


def test_select_files_prefers_csv_and_fills_range():
    chosen = select_files(parse_file_links(YEAR_HTML), "2026-10", "2026-11")
    assert [(lk.period, lk.fmt) for lk in chosen] == [
        ("2026-10", "xls"),
        ("2026-11", "csv"),
    ]


def test_select_files_raises_on_missing_month():
    with pytest.raises(ValueError, match="2026-09"):
        select_files(parse_file_links(YEAR_HTML), "2026-09", "2026-11")


def test_local_name_uses_period_and_extension():
    link = FileLink("2015-06", "xls", f"{UPLOADS}2015/08/x-nlixs.xlsx", "")
    assert local_name(link) == "2015-06.xlsx"
