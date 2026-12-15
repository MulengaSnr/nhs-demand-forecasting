import pandas as pd
import pytest

from nhs_forecast.data.build import ENGLAND, build_panel
from nhs_forecast.data.fill import apply_estimates, estimate_returns

ATT, ADM = "type1_attendances_unbooked", "type1_emergency_admissions"


def _providers(rows):
    cols = ["period", "org_code", "org_name", "region", ATT, ADM]
    return pd.DataFrame(rows, columns=cols)


def _missing(rows):
    return pd.DataFrame(rows, columns=["org_code", "org_name", "period", "status"])


@pytest.fixture
def providers():
    return _providers(
        [
            ("2016-01", "REST", "Rest", "LONDON", 800, 90),
            ("2017-01", "REST", "Rest", "LONDON", 1000, 100),
            ("2017-01", "GAP", "Gap", "LONDON", 500, 50),
            # Another gap trust: must not count as "rest of region".
            ("2016-01", "PART", "Part", "LONDON", 1, 1),
            ("2017-01", "PART", "Part", "LONDON", 9999, 9999),
            # Another region must not matter.
            ("2016-01", "FAR", "Far", "MIDLANDS", 7, 7),
        ]
    )


@pytest.fixture
def missing():
    return _missing(
        [
            ("GAP", "Gap", "2016-01", "missing"),
            ("PART", "Part", "2016-01", "partial"),
        ]
    )


def test_estimate_scales_next_year_by_rest_of_region(providers, missing):
    out = estimate_returns(providers, missing).set_index("org_code")
    assert out.loc["GAP", [ATT, ADM]].tolist() == [400, 45]
    assert out.loc["GAP", f"published_{ATT}"] == 0
    assert out.loc["PART", f"published_{ATT}"] == 1


def test_estimate_allows_for_leap_february():
    df = _providers(
        [
            ("2016-02", "REST", "Rest", "LONDON", 2900, 290),
            ("2017-02", "REST", "Rest", "LONDON", 2800, 280),
            ("2017-02", "GAP", "Gap", "LONDON", 280, 28),
        ]
    )
    out = estimate_returns(df, _missing([("GAP", "Gap", "2016-02", "missing")]))
    assert out.loc[0, [ATT, ADM]].tolist() == [290, 29]


def test_estimate_refuses_when_next_year_is_also_missing(providers):
    gaps = _missing(
        [
            ("GAP", "Gap", "2016-01", "missing"),
            ("GAP", "Gap", "2017-01", "missing"),
        ]
    )
    with pytest.raises(ValueError, match="No usable return for GAP in 2017-01"):
        estimate_returns(providers, gaps)


def test_filled_panel_replaces_partial_rows_and_marks_months(providers, missing):
    before = providers.copy()
    filled = apply_estimates(providers, estimate_returns(providers, missing))
    pd.testing.assert_frame_equal(providers, before)
    assert not filled.duplicated(["period", "org_code"]).any()

    panel = build_panel(filled).set_index(["region", "period"])
    # 800 published + 400 for GAP + 9999 * 0.8 for PART (its 1 is replaced)
    assert panel.loc[("LONDON", "2016-01"), ATT] == 800 + 400 + 7999
    assert panel.loc[("LONDON", "2016-01"), "filled"]
    assert panel.loc[(ENGLAND, "2016-01"), "filled"]
    assert not panel.loc[("MIDLANDS", "2016-01"), "filled"]
    assert not panel.loc[("LONDON", "2017-01"), "filled"]
