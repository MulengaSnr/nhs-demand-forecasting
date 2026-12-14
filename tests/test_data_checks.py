"""Data checks on the outputs of ``make data`` (step 1, written by Enock).

These read ``data/processed/`` and ``data/raw/``, which are not committed, so
every test skips when the files are missing (as in CI). Run them locally with::

    make data
    uv run pytest -m integration tests/test_data_checks.py

Each stub below says what to check. Replace its ``pytest.skip`` with your
assertions. The list matches ``data/README.md``.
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
    """2. No provider with Type 1 attendances has region UNMAPPED.

    Decide whether admissions count too: the build tolerates the single
    admission at NEH06 (see data/README.md).
    """
    pytest.skip("TODO (Enock): check 2")


def test_each_provider_has_one_region(providers):
    """3. Each ``org_code`` maps to exactly one ``region`` across all months."""
    pytest.skip("TODO (Enock): check 3")


def test_successors_continue_after_predecessors(providers, successors):
    """4. Each successor reports in the month after its predecessor's
    ``last_month_reported``, or was already reporting before it.

    Also worth asserting: the predecessor never reports after that month.
    """
    pytest.skip("TODO (Enock): check 4")


def test_regions_sum_to_england(panel):
    """5. For each month and each of TARGETS, the 7 regions sum to ENGLAND."""
    pytest.skip("TODO (Enock): check 5")


def test_england_matches_national_workbook(panel):
    """6. Apr 2019 to Mar 2020 England totals match the national time series.

    Those months' CSVs have no TOTAL row, so this is their only outside
    check. Download the "Monthly A&E Time Series" workbook from the index
    page into ``data/external/`` and compare Type 1 attendances and Type 1
    emergency admissions. Skip, with a message, if the file is absent.
    """
    pytest.skip("TODO (Enock): check 6")


def test_no_unexplained_jumps(panel):
    """7. Outside March to May 2020, no region's month-on-month change in
    either target exceeds a threshold you choose (say 30%).

    If some do, list them, find the reason, and either fix the data or
    record an explained exception here and in data/README.md.
    """
    pytest.skip("TODO (Enock): check 7")


# Keep these names imported for the checks above.
__all__ = ["TARGETS", "UNMAPPED"]
