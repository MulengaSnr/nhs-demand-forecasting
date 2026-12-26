<!--
Facts drafted by Claude on 18 December 2026 from docs/DESIGN.md, docs/MODEL_CARD.md and reports/.
Sections marked "Enock:" are left for Enock to write (step 8: Enock drafts, Claude edits).
Delete this comment once they are written.
-->

# NHS A&E demand forecasting

Monthly forecasts of A&E attendances and emergency admissions for England and its 7 NHS regions, 12 months ahead, with ranges, for regional urgent and emergency care planners.

![CI](https://github.com/MulengaSnr/nhs-demand-forecasting/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12-blue)
![Licence](https://img.shields.io/badge/licence-MIT-green)

**Status:** _Enock: choose one._ Modelling and the final test are complete. The Streamlit app runs locally with `make app`, but it is **not hosted**.

![The app: England attendance forecast with 80% and 95% ranges](reports/figures/app_forecast.png)

Documents: [Findings for planners](reports/findings.md) · [Model card](docs/MODEL_CARD.md) · [Design and evaluation protocol](docs/DESIGN.md) · [EDA notebook](notebooks/01_eda.ipynb)

## At a glance
| | |
|---|---|
| **Problem** | How much A&E demand and how many emergency admissions should a region plan for over the next 12 months, and how uncertain is that? |
| **Data** | NHS England, _A&E Attendances and Emergency Admissions_, monthly provider files, June 2015 to November 2026 (138 months, about 190 providers a month). Open Government Licence v3.0. Aggregate counts only |
| **Approach** | Classical time-series models per area (ETS, SARIMA), compared with LightGBM and baselines in a rolling backtest. The COVID period was handled three ways, then a held-out year was tested once under a protocol committed beforehand |
| **Result** | Final test (December 2025 to November 2026), 3 / 6 months ahead: MASE **0.38 / 0.43** for attendances and **0.26 / 0.35** for admissions, against **0.59 / 0.68** and **0.47 / 0.46** for "same month last year" |
| **Stack** | Python 3.12, pandas, statsmodels, LightGBM, Altair, Streamlit, uv, pytest, ruff, GitHub Actions |

## 1. Business problem
_Enock: why this matters, who decides, and what it costs to get it wrong. Facts to draw on, from `docs/DESIGN.md`, section 1:_
- The user is an NHS England regional urgent and emergency care planning lead, who sets the winter plan: escalation beds, extra staffing rotas and ambulance handover capacity.
- Most of that is committed 3 to 6 months ahead, and set towards the upper end of the expected range. A range that can be trusted is therefore worth more than a slightly better point forecast.

## 2. Objectives
Fixed before modelling (`docs/DESIGN.md`, section 3):
- Beat "same month last year" (seasonal naive) on MASE at 3 and 6 months ahead.
- Give 80% ranges that contain 75% to 85% of outcomes at those horizons.
- Show the forecasts, ranges and past accuracy in an app a planner can use without help.

## 3. Data
Two measures, for England and the 7 regions (16 series):
- **Type 1 A&E attendances, unbooked:** major emergency departments, which drive staffing.
- **Emergency admissions via type 1 A&E:** these drive bed demand.

The series are built from provider files rather than the national workbook, so they can be split by region and keep the same definition over time. Main data issues and how they were handled (`docs/DESIGN.md`, section 2):
- Booked appointments are in the published totals from August 2020, so only unbooked counts are used.
- Providers are mapped to the 7 current regions, and trust mergers are followed to the successor trust.
- 11 missing or part-reported trust-months in 2015 to 2017 are filled with estimates and not scored.
- COVID-19 (March 2020 to March 2021) is handled explicitly in the models.

Provenance, checksums and checks: [`data/README.md`](data/README.md).

## 4. Pipeline
```mermaid
flowchart LR
    A[NHS England monthly files] --> B[Download, checksum, parse] --> C[Region panel + data checks] --> D[Rolling backtest] --> E[Final test, run once] --> F[12-month forecast] --> G[Streamlit app]
```

## 5. Methodology
- **Rolling-origin backtest:** monthly origins from January 2017 to November 2025, with an expanding window and forecasts 1 to 12 months ahead. Each model is refitted at every origin and sees only data up to it.
- **Scored in groups, never averaged together:** before COVID, recovery and recent (April 2022 onwards). Recent is the main result. Forecasts of COVID months are scored separately.
- **Metrics:** MASE (unit-free, so areas can be compared), coverage of the 80% and 95% ranges, and the interval score.
- **Held-out test:** the last 12 months, run once by `make evaluate` under a protocol committed beforehand. The command refuses to run twice or with uncommitted changes.

## 6. Exploratory analysis
_Enock: three to five findings from [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb) (summary in section 8) that shaped the modelling, each with a figure. Candidates: the strong seasonal pattern, growth before COVID not resuming, the COVID shock and recovery, the missing trust returns, and differences between regions._

## 7. Model development
Compared on the recent backtest group (`docs/DESIGN.md`, section 5):
- **Baselines:** naive and seasonal naive.
- **ETS**, one model per area, with and without logs, trained on everything or with the COVID months treated as missing.
- **SARIMA**, one model per area, two sets of orders, each with three ways of handling COVID: train on everything, add dummies for the three COVID phases, or treat the COVID months as missing.
- **LightGBM**, one model across all areas, with lag and calendar features.
- **England directly, or as the sum of its regions.** Direct was kept, because the sum was not at least 5% better.

Chosen before the final test:

| Measure | Model |
|---|---|
| Attendances | SARIMA (0,1,1)(0,1,1)12 on logs, with COVID phase dummies |
| Admissions | ETS on logs, level and season, with the COVID months treated as missing |

## 8. Results
All 8 areas pooled, 3 / 6 months ahead. Backtest from `make backtest`, final test from `make evaluate`.

| Measure | Model | MASE, backtest | MASE, final test | 80% coverage, backtest | 80% coverage, final test |
|---|---|---|---|---|---|
| Attendances | Same month last year | 0.42 / 0.41 | 0.59 / 0.68 | 100% / 100% | 100% / 100% |
| Attendances | SARIMA with COVID dummies | **0.33 / 0.31** | **0.38 / 0.43** | 89% / 90% | 81% / 80% |
| Admissions | Same month last year | 0.70 / 0.69 | 0.47 / 0.46 | 97% / 97% | 100% / 100% |
| Admissions | ETS, COVID months dropped | **0.31 / 0.39** | **0.26 / 0.35** | 78% / 80% | 90% / 93% |

- Both models beat "same month last year" at 3 and 6 months, in the backtest and in the final test.
- The 80% ranges met the 75% to 85% target in one period for each measure, and were too wide in the other. One year is too short to judge coverage, so the backtest is the better evidence.
- At 12 months ahead, attendances still beat "same month last year" in the backtest (0.37 against 0.41), and admissions did not (0.68 against 0.68).

Scores by region are in the [model card](docs/MODEL_CARD.md).

## 9. Explainability
Both models are classical time-series models with few parameters. A forecast is the recent level carried forward with each month's usual seasonal pattern, so there are no features to explain. The data contains no personal data, and the forecasts inform a human planner. See the [model card](docs/MODEL_CARD.md).

## 10. Business interpretation
_Enock: what a planner should do with this, in plain English. Draw on the recommendations in [`reports/findings.md`](reports/findings.md)._

## 11. Limitations
- **April attendance forecasts run low:** 4.2% too low in the backtest and 5.1% in the final test. The likely cause, not tested, is one COVID dummy covering March to June 2020. The model is not changed after the test, so the app warns about it.
- **Autumn attendance forecasts ran low in the test year:** 3.8% to 5.0% too low from September to November. No cause has been tested.
- **Ranges:** coverage moved between the backtest and the final test, and one year of test data cannot settle whether the ranges are right.
- **Short history:** 138 months, with a 13-month COVID shock in the middle.
- **Publication lag:** NHS England publishes about 6 weeks after the end of each month, so "1 month ahead" is in practice almost 2. This was not simulated.
- **Scope:** demand only, not 4-hour performance. Monthly and regional, not daily or for single hospitals.
- **England is forecast directly,** so it does not add up exactly from the regional forecasts.

## 12. Run it yourself
```bash
git clone https://github.com/MulengaSnr/nhs-demand-forecasting.git
cd nhs-demand-forecasting
uv sync           # installs Python 3.12 and the dependencies
make check        # lint and tests
make app          # open the app, using the committed forecasts in app/data/
```

### Reproduce the analysis
```bash
make data         # download the NHS England files and build data/processed/panel.csv
make backtest     # score every model on past data, saved in reports/ (about 30 minutes)
make forecast     # refit the final models on all data and save the 12-month forecast for the app
```
`make evaluate` runs the final test. It has already been run once, and refuses to run while its results exist (see `docs/DESIGN.md`, section 4).

## 13. Project structure
```
├── app/            Streamlit app and the forecasts it shows (app/data/)
├── configs/        parameters, final model choice, test-panel checksum
├── data/           raw / external / processed (gitignored) + provenance README
├── docs/           design and evaluation protocol, model card
├── notebooks/      EDA
├── reports/        findings.md, backtest and final-test scores, figures
├── src/nhs_forecast/
│   ├── data/        download, parse, region mapping, filling, checks
│   ├── evaluation/  backtest harness, metrics, final test
│   ├── models/      baselines, ETS, SARIMA, LightGBM
│   └── forecast.py  next-12-month forecast for the app
└── tests/
```

## 14. Next steps
_Enock: your own list. Candidates from the findings and the design:_
- _Host the app on Streamlit Community Cloud (it would be public)._
- _A new design and test that gives April 2020 its own COVID dummy, and looks for the cause of the low autumn forecasts._
- _Refit monthly as NHS England publishes new data._

## Author
**Enock Mulenga**, Data Scientist · [LinkedIn](https://www.linkedin.com/in/enock-mulenga-8472ba137) · [Portfolio](https://mulengasnr.github.io)
