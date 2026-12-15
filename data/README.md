# Data

Raw and processed data are **not committed** (see `.gitignore`). Run `make data` to recreate them. It downloads one file per month, records each file's URL and SHA-256 in `raw/manifest.json`, and writes `processed/panel.csv`.

## Provenance and licences

| Dataset | Source (URL) | Licence | Retrieved | Contains personal data? | Notes |
|---|---|---|---|---|---|
| A&E Attendances and Emergency Admissions, monthly provider files | https://www.england.nhs.uk/statistics/statistical-work-areas/ae-waiting-times-and-activity/ | Open Government Licence v3.0 | 14 Dec 2026 (see `raw/manifest.json`) | No: aggregate counts per provider per month | June 2015 to November 2026; see `docs/DESIGN.md` for series breaks |
| Monthly A&E time series (England) | same page | Open Government Licence v3.0 | 15 Dec 2026 (November 2026 edition), by hand into `external/` | No | Check 6: Apr 2019 to Mar 2020, the months whose CSVs carry no TOTAL row. From August 2020 its attendances include booked appointments, so they are higher than the panel's |

## Folders
- `raw/` – untouched source files, never edited by hand
- `external/` – reference data (lookups, boundaries)
- `processed/` – outputs of `src/` pipelines; always reproducible from `raw/`

## What `make data` produces

| File | Rows | Content |
|---|---|---|
| `processed/providers.csv` | 30,224 | One row per provider per month, **as published**: published region, mapped `region`, both targets |
| `processed/filled_returns.csv` | 11 | Estimates for missing or part-reported trust-months, with the published values they replace |
| `processed/panel.csv` | 1,104 | 138 months × (England + 7 regions), both targets, estimates included. `filled` is True where a trust was estimated |

**Two source layouts.** CSVs from April 2018 (all but July 2021), spreadsheets before that. CSV columns were prefixed `Number of ` until March 2020; the parser strips the prefix. CSVs carry a `TOTAL` row, which is dropped. From August 2020 the CSV Type 1 column and the spreadsheet `Non-Booked Data` sheet both exclude booked appointments.

**Region mapping** (`src/nhs_forecast/data/regions.py`). Each provider takes the region from its latest month under one of the 7 current labels (used from April 2019). Nine trusts merged before then; they take their successor's region from `configs/trust_successors.csv`. One minor-injury unit (`NEH06`, last reported March 2019) stays unmapped; it reported no Type 1 attendances and one emergency admission in all 138 months, which is dropped.

**Checks run on 14 Dec 2026.** For the 126 months whose file has a published England or TOTAL row, the published provider sums equal it exactly, for both targets. The panel differs only in the 11 filled months. Regions sum exactly to England.

### Data checks (step 1)
In `tests/test_data_checks.py`, marked `@pytest.mark.integration`. They read `processed/`, so they skip in CI. Run them with `uv run pytest -m integration tests/test_data_checks.py`. All 8 passed on 15 Dec 2026.
1. Every month from 2015-06 to 2026-11 is present for England and all 7 regions, with no gaps or duplicates.
2. No provider with Type 1 activity is `UNMAPPED`, except the single admission at `NEH06`.
3. Each provider maps to exactly one region across all months.
4. Each successor in `trust_successors.csv` has Type 1 attendances in the month after its predecessor's `last_month_reported`, and that month really is the predecessor's last.
5. Regional totals sum to England, for both targets.
6. Apr 2019 to Mar 2020 England totals equal the national time-series workbook exactly, for both targets.
7. No month-on-month change in the count per day exceeds 20% outside March to May 2020. Counts are per day because month length alone makes March about 11% higher than February. The largest change outside those months is 17%, in March 2021, so there are no exceptions to explain. This limit is too loose to catch one missing trust, which is why check 8 was added.
8. Every trust that is missing for a month, or under half its usual attendances, is listed in `configs/missing_returns.csv`, filled and marked. The panel equals the published totals plus exactly what was filled in. A trust that stops reporting for good is not caught.

**Filled gaps** (`src/nhs_forecast/data/fill.py`; method and accuracy in `docs/DESIGN.md`, section 2). Three trusts are missing, or only partly reported, in the published files: Sheffield Teaching Hospitals (`RHQ`), October 2015 to April 2016; Rotherham (`RFR`), November and December 2016; East and North Hertfordshire (`RWH`), September and October 2017. Without estimates, their regions would be 2% to 6% too low.

**For check 6,** download "Monthly A&E Time Series" (XLS) from the source page into `external/`, keeping its `Monthly-AE-Time-Series...` file name. The check skips without it.

## Data protection
Only public, synthetic or properly licensed data is used. No real patient, client or employer data. Where a dataset relates to people, note the lawful basis or anonymisation status and any UK GDPR considerations.
