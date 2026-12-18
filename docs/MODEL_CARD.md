# Model card: NHS A&E demand forecasts

_Based on Mitchell et al. (2019), "Model Cards for Model Reporting". Facts filled in by Claude on 18 December 2026 from `docs/DESIGN.md` and `reports/`. Sections marked **Enock** are left for Enock to write._

## Model details
- **What it forecasts:** monthly demand for the next 12 months, for England and its 7 NHS England regions, with 80% and 95% ranges.
- **Two models, one per measure** (chosen 17 December 2026 from the backtest, before the final test; `configs/default.yaml`, `final_models`):

  | Measure | Model | Code |
  |---|---|---|
  | Type 1 A&E attendances, unbooked | SARIMA (0,1,1)(0,1,1)12 on logs of counts per day, with 3 COVID dummies | `sarima_011_dummies`, `src/nhs_forecast/models/sarima.py` |
  | Emergency admissions via type 1 A&E | ETS (level and 12 seasonal effects, no trend) on logs of counts per day, with March 2020 to March 2021 treated as missing | `ets_log_drop`, `src/nhs_forecast/models/ets.py` |

- **One model per area:** each of the 8 areas is fitted separately. England is forecast directly, not as the sum of the regions, so the regions do not add up exactly to England.
- **COVID dummies (SARIMA):** first wave (March to June 2020), summer 2020 (July to October 2020), second wave (November 2020 to March 2021).
- **Ranges:** from each model's state-space form. They do not allow for uncertainty in the fitted parameters.
- **Point forecast:** because the models work on logs, the point forecast is the median, not the mean.
- **Libraries:** `statsmodels`. No AutoML or all-in-one forecasting frameworks.
- **Version:** final test run at commit `fb2bd99`. The app's forecasts come from `make forecast`, refitted on all data to November 2026, with the settings unchanged.
- **Owner:** Enock Mulenga
- **Date:** 2026-12-18

## Intended use
- **Primary user:** an NHS England regional urgent and emergency care planning lead, setting the winter plan (escalation beds, extra staffing rotas, ambulance handover capacity), most of which is committed 3 to 6 months ahead (`DESIGN.md`, section 1).
- **Decision supported:** how much demand to plan for, month by month, and how uncertain that is. Plans are set towards the upper end of the range.
- **Out of scope** (`DESIGN.md`, section 1):
  - 4-hour performance, which depends on capacity as well as demand.
  - Daily or hourly forecasts, or forecasts for a single hospital or trust.
  - Booked appointments, and type 2 and 3 attendances.
- **Enock:** _add any use you would warn against, such as using the forecasts as targets or to judge a region's performance._

## Training and evaluation data
- **Source:** NHS England, _A&E Attendances and Emergency Admissions_, monthly provider-level files, under the Open Government Licence v3.0. Counts only, with no patient-level data.
- **Period:** June 2015 to November 2026, 138 months. Providers are summed into the 7 current regions, and England is the sum of the regions.
- **Data changes** (`DESIGN.md`, section 2):
  - Unbooked attendances only, because published totals include booked appointments from August 2020.
  - Older region codes are mapped to the current regions, and trust mergers are followed to the successor trust.
  - Missing or part-reported returns at 3 trusts in 2015 to 2017 are filled with estimates (about 3% error for attendances and 4% to 6% for admissions at trust level, under 1% of a region). Filled months are not scored.
- **Development:** a rolling backtest with monthly origins from January 2017 to November 2025, an expanding window, and forecasts 1 to 12 months ahead. The main results come from the recent group (forecast months from April 2022). Forecasts for COVID months are scored separately.
- **Final test:** December 2025 to November 2026, held out and run once on 17 December 2026. Rolling origins November 2025 to October 2026, refitted at each origin.

## Metrics
- **MASE**, scaled by the in-sample error of "same month last year" (seasonal naive). It has no units, so areas of different size can be averaged. Lower is better.
- **Coverage** of the 80% and 95% ranges, and the **interval score** (Winkler), because a planner who plans to the top of the range needs ranges that can be trusted.
- **Success criterion,** fixed before modelling: MASE below seasonal naive at 3 and 6 months ahead, and the 80% range covering 75% to 85% of outcomes at both.

All 8 areas pooled. Backtest = recent group (352 forecasts at each horizon). Final test = 80 forecasts at 3 months and 56 at 6 months.

| Measure | Result | Backtest | Final test | Seasonal naive, final test |
|---|---|---|---|---|
| Attendances | MASE, 3 / 6 months | 0.33 / 0.31 | 0.38 / 0.43 | 0.59 / 0.68 |
| Attendances | 80% coverage, 3 / 6 months | 89% / 90% | 81% / 80% | 100% / 100% |
| Attendances | 95% coverage, 3 / 6 months | 99% / 99% | 100% / 100% | 100% / 100% |
| Attendances | Meets the criterion? | No: ranges too wide | Yes | |
| Admissions | MASE, 3 / 6 months | 0.31 / 0.39 | 0.26 / 0.35 | 0.47 / 0.46 |
| Admissions | 80% coverage, 3 / 6 months | 78% / 80% | 90% / 93% | 100% / 100% |
| Admissions | 95% coverage, 3 / 6 months | 97% / 94% | 100% / 100% | 100% / 100% |
| Admissions | Meets the criterion? | Yes | No: ranges too wide | |

**At 12 months ahead:** in the backtest, attendances scored 0.37 against 0.41 for seasonal naive, and admissions 0.68 against 0.68. In the final test, with only 8 forecasts each, attendances scored 0.93 against 0.94, and admissions 0.45 against 0.45.

**Bias in the final test:** at 3 and 6 months ahead, attendance forecasts were 3.3% too low on average and admission forecasts 0.2% too high (`reports/final_test_forecasts.csv`).

Sources: `reports/backtest_scores.csv`, `reports/final_test_scores.csv`.

## Performance by region
"Fairness" here means whether some regions get worse forecasts than others. Final test, MASE and 80% coverage at 3 / 6 months, from `reports/final_test_by_region.csv`. Each area has 10 forecasts at 3 months and 7 at 6 months, so these are hints, not a ranking.

| Area | Attendances MASE | Attendances 80% coverage | Admissions MASE | Admissions 80% coverage |
|---|---|---|---|---|
| England | 0.39 / 0.45 | 80% / 71% | 0.17 / 0.23 | 100% / 100% |
| East of England | 0.41 / 0.44 | 80% / 71% | 0.33 / 0.54 | 70% / 86% |
| London | 0.49 / 0.60 | 60% / 71% | 0.21 / 0.12 | 100% / 100% |
| Midlands | 0.17 / 0.14 | 90% / 100% | 0.35 / 0.63 | 70% / 71% |
| North East and Yorkshire | 0.52 / 0.65 | 70% / 57% | 0.28 / 0.24 | 100% / 100% |
| North West | 0.35 / 0.34 | 90% / 86% | 0.16 / 0.17 | 100% / 100% |
| South East | 0.38 / 0.39 | 90% / 100% | 0.33 / 0.44 | 90% / 86% |
| South West | 0.32 / 0.41 | 90% / 86% | 0.23 / 0.44 | 90% / 100% |

MASE is scaled within each area, so it can be compared across areas.

## Explainability
- Both are classical time-series models with few parameters. A forecast is this year's level carried forward with each month's usual seasonal pattern. Neither uses any other inputs.
- There are no feature importances or SHAP values, because there are no features to explain. The fitted level, seasonal effects and COVID dummy effects can be read from the fitted model.
- **Enock:** _say how you would explain a single forecast to a planner, for example "last winter's level, plus December's usual rise"._

## Ethical considerations and UK GDPR
- **Personal data:** none. The inputs are monthly counts for each provider, published openly by NHS England under the Open Government Licence v3.0. Health data about individuals would be special-category data under UK GDPR Article 9, but none is used.
- **Automated decisions:** none about individuals, so UK GDPR Article 22 does not apply. The forecasts inform a human planner.
- **Enock:** _note any risk of misuse, such as treating a low forecast as a reason to cut capacity, and how the app guards against it._

## Limitations and risks
- **Attendances forecast too low in April:** 4.2% too low in the backtest and 4.4% in the final test, at 3 and 6 months ahead. The likely cause, not tested, is one COVID dummy covering March to June 2020, although April fell far more than the other months. The protocol does not allow changing the model after the test, so the app warns about it (`DESIGN.md`, end of section 4).
- **Attendances forecast too low in the autumn of the test year:** September 5.3%, October 4.3% and November 5.7% too low. No cause has been tested.
- **Coverage moved between the backtest and the final test.** Of 33 past one-year windows, coverage was in the target range at both horizons in only 2 (attendances) and 4 (admissions). One year cannot show whether the ranges are right.
- **Short history:** 138 months, with a 13-month COVID shock in the middle.
- **Publication lag:** NHS England publishes about 6 weeks after the end of each month, so a "1 month ahead" forecast is in practice almost 2 months ahead. This was not simulated.
- **Model choice:** 12 versions were compared for each measure, so some of the chosen model's lead in the backtest may be luck. The final test, run once, guards against this.
- **Enock:** _add any risks you see for a planner._

## Monitoring
- **In the app:** an area gets a warning if, over the latest 3 months, its forecasts made 3 months ahead were off by 3% or more on average (`DRIFT_WARNING` in `app/streamlit_app.py`). England attendances show one now, at 4.5% too low.
- **Refitting:** `make forecast` refits both models to the latest data with the settings unchanged. It is run by hand. Nothing is scheduled.
- **Enock:** _decide how often to refit, what should trigger a review of the model itself (for example the warning showing for 3 months in a row, or 80% coverage outside 70% to 90% over a year), and who would act on it._
