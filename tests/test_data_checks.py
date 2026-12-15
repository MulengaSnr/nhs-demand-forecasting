"""Data checks on the outputs of ``make data`` (step 1).

These read ``data/processed/`` and ``data/raw/``, which are not committed, so
every test skips when the files are missing (as in CI). Run them locally with::

    make data
    uv run pytest -m integration tests/test_data_checks.py

The numbered list matches ``data/README.md``. Check 6 also needs the national
workbook in ``data/external/`` and skips without it.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from nhs_forecast.config import PROJECT_ROOT, load_config
from nhs_forecast.data.build import ENGLAND
from nhs_forecast.data.parse import TARGETS
from nhs_forecast.data.regions import REGIONS, UNMAPPED

pytestmark = pytest.mark.integration

CONFIG = load_config()
PROCESSED = PROJECT_ROOT / CONFIG["paths"]["processed"]
RAW = PROJECT_ROOT / CONFIG["paths"]["raw"]
SUCCESSORS = PROJECT_ROOT / "configs" / "trust_successors.csv"
START, END = CONFIG["data"]["start"], CONFIG["data"]["end"]
GEOGRAPHIES = [ENGLAND, *REGIONS]
ATTENDANCES, ADMISSIONS = TARGETS

# Largest acceptable month-on-month change in a region's count per day.
MAX_DAILY_CHANGE = 0.20
COVID_SHOCK = ["2020-03", "2020-04", "2020-05"]

# Check 8: a trust of at least this size, in attendances a month, should never
# fall below this share of its usual level for a month.
SMALLEST_TRUST = 2000
LOWEST_SHARE = 0.5

# National workbook column header for each target.
WORKBOOK_COLUMNS = {
    ATTENDANCES: "Type 1 Departments - Major A&E",
    ADMISSIONS: "Emergency Admissions via Type 1 A&E",
}


def _read(path: Path, **kwargs) -> pd.DataFrame:
    if not path.exists():
        pytest.skip(f"{path.name} not found: run `make data` first")
    return pd.read_csv(path, **kwargs)


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    """Region-month panel: ``period``, ``region`` and the two targets."""
    return _read(PROCESSED / "panel.csv", dtype={"period": "string"})


@pytest.fixture(scope="module")
def providers() -> pd.DataFrame:
    """Provider-month table, including the mapped ``region`` column."""
    return _read(PROCESSED / "providers.csv", dtype={"period": "string"})


@pytest.fixture(scope="module")
def filled_returns() -> pd.DataFrame:
    """Estimated trust-months, with the published values they replace."""
    return _read(PROCESSED / "filled_returns.csv", dtype={"period": "string"})


@pytest.fixture(scope="module")
def successors() -> pd.DataFrame:
    """The merger lookup from ``configs/trust_successors.csv``."""
    return pd.read_csv(SUCCESSORS, dtype="string")


def test_panel_is_complete(panel):
    """1. Every month START..END is present once for each of GEOGRAPHIES.

    Also checks that no row is outside the range or names an unknown
    geography, and that no target value is missing or negative.
    """
    months = [str(p) for p in pd.period_range(START, END, freq="M")]
    expected = pd.MultiIndex.from_product(
        [months, GEOGRAPHIES], names=["period", "region"]
    )
    actual = pd.MultiIndex.from_frame(panel[["period", "region"]])

    duplicates = actual[actual.duplicated()].unique().tolist()
    assert not duplicates, f"Duplicate (period, region) rows: {duplicates[:10]}"

    missing = expected.difference(actual).tolist()
    assert not missing, f"{len(missing)} missing (period, region): {missing[:10]}"

    extra = actual.difference(expected).tolist()
    assert not extra, f"{len(extra)} unexpected (period, region): {extra[:10]}"

    values = panel[TARGETS]
    assert values.notna().all().all(), "Missing target values in the panel"
    assert (values >= 0).all().all(), "Negative target values in the panel"


def test_no_unmapped_type1_activity(providers):
    """2. No provider with Type 1 activity has region UNMAPPED.

    The one known exception is a single emergency admission at NEH06, a minor
    injury unit (see data/README.md). Anything beyond that fails.
    """
    unmapped = providers[providers["region"] == UNMAPPED]
    totals = unmapped.groupby("org_code")[TARGETS].sum()
    active = totals[(totals > 0).any(axis=1)]
    expected = {"NEH06": {ATTENDANCES: 0, ADMISSIONS: 1}}
    assert active.to_dict("index") == expected


def test_each_provider_has_one_region(providers):
    """3. Each ``org_code`` maps to exactly one ``region`` across all months."""
    assert providers["region"].isin([*REGIONS, UNMAPPED]).all(), (
        "Missing or unknown region label"
    )
    counts = providers.groupby("org_code")["region"].nunique()
    several = counts[counts != 1]
    assert several.empty, f"Providers in several regions: {several.to_dict()}"


def test_successors_continue_after_predecessors(providers, successors):
    """4. Each successor has Type 1 attendances in the month after its
    predecessor's ``last_month_reported``, so no activity is lost at a merger.

    Also checks that ``last_month_reported`` really is the predecessor's last
    month, so a merger is never double counted.
    """
    active = providers[providers[ATTENDANCES] > 0]
    months = active.groupby("org_code")["period"].agg(set).to_dict()
    problems = []
    for row in successors.itertuples():
        last = row.last_month_reported
        following = str(pd.Period(last, "M") + 1)
        actual_last = max(months.get(row.predecessor_code, {"never"}))
        if actual_last != last:
            problems.append(
                f"{row.predecessor_code} last reported {actual_last}, not {last}"
            )
        if following not in months.get(row.successor_code, set()):
            problems.append(f"{row.successor_code} has no activity in {following}")
    assert not problems, "; ".join(problems)


def test_regions_sum_to_england(panel):
    """5. For each month and each of TARGETS, the 7 regions sum to ENGLAND."""
    is_england = panel["region"] == ENGLAND
    england = panel[is_england].set_index("period")[TARGETS].sort_index()
    regions = panel[~is_england].groupby("period")[TARGETS].sum()
    pd.testing.assert_frame_equal(regions, england)


def _national_series(path: Path) -> pd.DataFrame:
    """Read both targets from the workbook's Activity sheet, by month."""
    sheet = pd.read_excel(path, sheet_name="Activity", header=None)
    header = sheet.index[(sheet == "Period").any(axis=1)][0]
    table = sheet.iloc[header + 1 :].set_axis(sheet.iloc[header], axis=1)
    table = table.dropna(subset=["Period"])
    table.index = pd.to_datetime(table["Period"]).dt.strftime("%Y-%m")
    names = {column: target for target, column in WORKBOOK_COLUMNS.items()}
    return table[list(names)].rename(columns=names)


def test_england_matches_national_workbook(panel):
    """6. Apr 2019 to Mar 2020 England totals match the national time series.

    Those months' CSVs have no TOTAL row, so this is their only outside check.
    Later months cannot be compared this way: from August 2020 the workbook
    includes booked attendances and the panel does not.
    """
    files = sorted((PROJECT_ROOT / "data" / "external").glob("Monthly-AE-Time-Series*"))
    if not files:
        pytest.skip("National workbook not in data/external/: see data/README.md")
    assert len(files) == 1, f"Keep only one workbook: {[f.name for f in files]}"

    months = [str(p) for p in pd.period_range("2019-04", "2020-03", freq="M")]
    england = panel[panel["region"] == ENGLAND].set_index("period")
    ours = england.loc[months, TARGETS]
    published = _national_series(files[0]).loc[months, TARGETS]
    difference = ours - published
    wrong = difference[(difference != 0).any(axis=1)]
    assert wrong.empty, f"Panel minus published:\n{wrong}"


def test_no_unexplained_jumps(panel):
    """7. Outside March to May 2020, no geography's month-on-month change in
    either target exceeds MAX_DAILY_CHANGE.

    Counts are divided by days in the month first. Otherwise every February
    to March shows a rise of about 11% that is only calendar length.
    """
    jumps = []
    for target in TARGETS:
        wide = panel.pivot(index="period", columns="region", values=target)
        days = pd.PeriodIndex(wide.index, freq="M").days_in_month
        change = wide.div(days, axis=0).pct_change().drop(index=COVID_SHOCK)
        large = change.stack()
        large = large[large.abs() > MAX_DAILY_CHANGE]
        jumps += [f"{target} {key}: {value:+.1%}" for key, value in large.items()]
    assert not jumps, f"Unexplained jumps: {jumps}"


def _missing_returns(providers: pd.DataFrame) -> set[tuple[str, str]]:
    """Find trust-months with no, or far too few, Type 1 attendances.

    Each month is compared with the trust's median over the 25 months around
    it. Only gaps inside a trust's reporting life can be seen, so a trust that
    stops for good is not flagged. The COVID period is skipped.
    """
    months = [str(p) for p in pd.period_range(START, END, freq="M")]
    wide = providers.pivot_table(
        index="period", columns="org_code", values=ATTENDANCES, aggfunc="sum"
    )
    wide = wide.reindex(months).fillna(0)
    covid_start, covid_end = CONFIG["covid_period"]
    found = set()
    for code, series in wide.items():
        active = series[series > 0]
        if active.empty or active.median() < SMALLEST_TRUST:
            continue
        life = series.loc[active.index.min() : active.index.max()]
        usual = life.where(life > 0).rolling(25, center=True, min_periods=6).median()
        low = life < LOWEST_SHARE * usual
        low &= (life.index < covid_start) | (life.index > covid_end)
        found |= {(code, period) for period in life.index[low]}
    return found


def test_missing_returns_are_known_and_filled(providers, filled_returns, panel):
    """8. Every trust missing for a month is listed, filled and marked.

    If this fails on a new trust, find out why it is missing, then add it to
    ``configs/missing_returns.csv`` and data/README.md.
    """
    listed = set(zip(filled_returns["org_code"], filled_returns["period"], strict=True))
    unlisted = sorted(_missing_returns(providers) - listed)
    assert not unlisted, f"Missing returns not filled: {unlisted}"

    expected = set(zip(filled_returns["region"], filled_returns["period"], strict=True))
    expected |= {(ENGLAND, period) for period in filled_returns["period"]}
    marked = panel[panel["filled"]]
    assert set(zip(marked["region"], marked["period"], strict=True)) == expected

    # The panel must equal published totals plus exactly what was filled in.
    added = (
        filled_returns[TARGETS].to_numpy()
        - filled_returns[[f"published_{t}" for t in TARGETS]].to_numpy()
    )
    published = providers.loc[providers["region"] != UNMAPPED, TARGETS].sum()
    england = panel.loc[panel["region"] == ENGLAND, TARGETS].sum()
    assert (england - published).tolist() == added.sum(axis=0).tolist()
