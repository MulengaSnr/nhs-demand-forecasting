# Data

Raw and processed data are **not committed** (see `.gitignore`). Run the download step in the main README to recreate them.

## Provenance and licences

| Dataset | Source (URL) | Licence | Retrieved | Contains personal data? | Notes |
|---|---|---|---|---|---|
| A&E Attendances and Emergency Admissions, monthly provider files | https://www.england.nhs.uk/statistics/statistical-work-areas/ae-waiting-times-and-activity/ | Open Government Licence v3.0 | _set by step 1_ | No: aggregate counts per provider per month | June 2015 to November 2026; see `docs/DESIGN.md` for series breaks |
| Monthly A&E time series (England) | same page | Open Government Licence v3.0 | _set by step 1_ | No | Used only to check that provider totals add up |

## Folders
- `raw/` – untouched source files, never edited by hand
- `external/` – reference data (lookups, boundaries)
- `processed/` – outputs of `src/` pipelines; always reproducible from `raw/`

## Data protection
Only public, synthetic or properly licensed data is used. No real patient, client or employer data. Where a dataset relates to people, note the lawful basis or anonymisation status and any UK GDPR considerations.
