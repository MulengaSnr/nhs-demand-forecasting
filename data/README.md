# Data

Raw and processed data are **not committed** (see `.gitignore`). Run `make data` to recreate them. It downloads one file per month, records each file's URL and SHA-256 in `raw/manifest.json`, and writes `processed/panel.csv`.

## Provenance and licences

| Dataset | Source (URL) | Licence | Retrieved | Contains personal data? | Notes |
|---|---|---|---|---|---|
| A&E Attendances and Emergency Admissions, monthly provider files | https://www.england.nhs.uk/statistics/statistical-work-areas/ae-waiting-times-and-activity/ | Open Government Licence v3.0 | 14 Dec 2026 (see `raw/manifest.json`) | No: aggregate counts per provider per month | June 2015 to November 2026; see `docs/DESIGN.md` for series breaks |
| Monthly A&E time series (England) | same page | Open Government Licence v3.0 | not yet downloaded | No | Planned check for Apr 2019 to Mar 2020, the months whose CSVs carry no TOTAL row |

## Folders
- `raw/` – untouched source files, never edited by hand
- `external/` – reference data (lookups, boundaries)
- `processed/` – outputs of `src/` pipelines; always reproducible from `raw/`

## What `make data` produces

| File | Rows | Content |
|---|---|---|
| `processed/providers.csv` | 30,224 | One row per provider per month: published region, mapped `region`, both targets |
| `processed/panel.csv` | 1,104 | 138 months × (England + 7 regions), both targets |

**Two source layouts.** CSVs from April 2018 (all but July 2021), spreadsheets before that. CSV columns were prefixed `Number of ` until March 2020; the parser strips the prefix. CSVs carry a `TOTAL` row, which is dropped. From August 2020 the CSV Type 1 column and the spreadsheet `Non-Booked Data` sheet both exclude booked appointments.

**Region mapping** (`src/nhs_forecast/data/regions.py`). Each provider takes the region from its latest month under one of the 7 current labels (used from April 2019). Nine trusts merged before then; they take their successor's region from `configs/trust_successors.csv`. One minor-injury unit (`NEH06`, last reported March 2019) stays unmapped; it reported no Type 1 attendances and one emergency admission in all 138 months, which is dropped.

**Checks run on 14 Dec 2026.** For the 126 months whose file has a published England or TOTAL row, the provider sums equal it exactly, for both targets. Regions sum exactly to England.

### Region-mapping checks: Enock to write (step 1)
Write these in `tests/test_data_checks.py`, marked `@pytest.mark.integration`, reading `processed/`:
1. Every month from 2015-06 to 2026-11 is present for England and all 7 regions, with no gaps or duplicates.
2. No provider with Type 1 activity is `UNMAPPED`.
3. Each provider maps to exactly one region across all months.
4. Each successor in `trust_successors.csv` reports in the month after its predecessor's `last_month_reported` (or already existed).
5. Regional totals sum to England, for both targets.
6. Apr 2019 to Mar 2020 England totals match the national time-series workbook.
7. No region's month-on-month change exceeds a threshold you choose (say 30%) outside March to May 2020; list any that do and explain them.

## Data protection
Only public, synthetic or properly licensed data is used. No real patient, client or employer data. Where a dataset relates to people, note the lawful basis or anonymisation status and any UK GDPR considerations.
