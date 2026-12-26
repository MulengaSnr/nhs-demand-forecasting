# Design: NHS A&E demand forecasting

_Drafted 14 December 2026. Status: **approved by Enock, 14 December 2026.**_

## 1. Problem and decision-maker

**Decision-maker:** an NHS England regional urgent and emergency care (UEC) planning lead. They set the winter plan: escalation beds, extra staffing rotas and ambulance handover capacity. Most of this has to be committed 3 to 6 months ahead.

**Decision supported:** how much A&E demand and how many emergency admissions to plan for, month by month, over the next 12 months, and how uncertain that figure is. The plan is set at the upper end of the range, so a prediction interval that can be trusted is worth more than a slightly better point forecast.

**What this project is not:** it does not forecast 4-hour performance, which depends on capacity as well as demand. It is not a daily or hourly forecast for one hospital.

## 2. Data

Source: NHS England, *A&E Attendances and Emergency Admissions*, monthly provider-level CSV files. Open Government Licence v3.0. All counts are aggregates with no patient-level data.

| Item | Detail |
|---|---|
| Unit | Provider (trust or independent sector), per calendar month |
| Range used | **June 2015 to November 2026**, about 138 months |
| Region | `Parent Org` column: the 7 NHS England regions in current files |
| Size | About 190 providers a month |

**Why provider files and not the national time-series workbook:** the workbook gives England totals only, and they include booked appointments from August 2020 onwards. The provider files report booked appointments in separate columns. Building the series from provider files gives a regional breakdown and a definition that stays the same over time.

### Known breaks (from the publisher's notes, checked 14 Dec 2026)
| Period | Issue | Handling |
|---|---|---|
| Nov 2010 to May 2015 | Estimated from weekly data | Excluded: the series starts June 2015 |
| From Aug 2020 | Booked appointments included in the published totals | Use **unbooked** counts only, so the definition is consistent |
| Aug 2022 to Feb 2023 | Cyber attack: shortfall in Type 3 counts | Type 3 is not a target. Flagged in the data checks |
| Mar 2020 to about Mar 2021 | COVID-19: demand collapsed, then recovered | Compared explicitly (section 4) |
| Before April 2020 | Older region structure (4 regions) | Map each provider's `Org Code` to its current region; trust mergers handled with a successor lookup |
| Oct 2015 to Apr 2016; Nov to Dec 2016; Sep to Oct 2017 | Returns missing or incomplete for Sheffield Teaching Hospitals, Rotherham, and East and North Hertfordshire. Their regions are 2% to 6% too low | Found in the EDA (section 7). Filled with estimates, as described below the table |
| May 2019 to May 2023 | CRS field testing | Affects 4-hour performance data only. Activity data is unaffected, so no action |

**Filling missing returns** (agreed 15 December 2026, before any modelling). For each missing or part-reported month at those three trusts, and for each target:

> estimate = the trust's count per day in the same month a year later × (rest of region this month ÷ rest of region a year later)

- "Rest of region" leaves out all three trusts, so one gap does not affect the estimate for another.
- A part-reported month is replaced in full.
- Filled months are marked in the data, and England is the sum of the filled regions.
- No other trust is changed. Sudden jumps in a trust's published figures are kept.
- An eighth data check flags any other trust that is missing for a month.

_Accuracy, tested on months before COVID where the true figure is known:_ for a single trust, the typical error is about 3% for attendances and 4% to 6% for admissions, which is well under 1% of a region. **One known weakness:** Rotherham's attendances rose by about a quarter in July 2017, between the missing months and the year used to estimate them. Its two attendance estimates are therefore about 27% too high, which adds just under 1% to the region in November and December 2016.

## 3. Targets, horizon and metrics

**Targets** (2 series × 8 geographies = 16 series):
- **Type 1 A&E attendances, unbooked:** major emergency departments, which drive staffing.
- **Emergency admissions via Type 1 A&E:** these drive bed demand.

**Geographies:** England, plus the 7 regions. England is forecast both directly and as the sum of the regional forecasts, and the two are compared.

**Horizon:** 1 to 12 months ahead, reported for horizons 1, 3, 6 and 12.

**Metrics:**
- **MASE**, scaled by the seasonal-naive in-sample error. It is unit-free, so regions of different size can be compared and averaged.
- **Coverage of the 80% and 95% prediction intervals**, plus the **interval score** (Winkler). Calibrated intervals are the main thing the decision-maker needs (section 1).
- MAPE is reported only as a readable extra, never used to choose between models.

**Success criterion:** beat the **seasonal-naive** forecast on MASE at horizons 3 and 6 in rolling backtests, on the recent group (section 4), with 80% intervals covering 75% to 85% of outcomes. If no model does, the finding is that "same month last year" is hard to beat, and it is reported honestly.

## 4. Evaluation protocol: fixed before any modelling

- **Test set:** the last 12 months (**December 2025 to November 2026**), held out. It is evaluated **once**, at the end, with the protocol committed beforehand. The same rule was used in project 1.
- **Development:** rolling-origin backtest on data before December 2025. Forecast origins are monthly from 2017 onwards, with an expanding window and forecasts out to 12 months ahead.
- **COVID handling:** three options are compared in backtest: (a) train on everything, (b) add three intervention dummies, one per phase: first wave (March to June 2020), summer 2020 (July to October 2020) and second wave (November 2020 to March 2021), (c) drop that period from training. Forecast origins inside the COVID period are scored separately, so they do not dominate the averages. _The phases were agreed on 15 December 2026, before any modelling; see `notebooks/01_eda.ipynb`, section 4._
- **No leakage:** features at each origin use only data available at that origin. NHS England publishes about 6 weeks after the end of each month, so a 1-month-ahead forecast is in practice almost 2 months ahead. This is noted, and not simulated.
- **One small exception to "no leakage":** the filled returns (section 2) are estimated from figures a year later. Origins from January 2017 to late 2018 can therefore see a trace of the future in up to 11 trust-months, each about 2% to 6% of one region. Every model sees the same data, so comparisons stay fair. The final test is not affected.
- **Scoring rules** (agreed 15 December 2026, before any model was run):
    - Forecasts made before the COVID period for months inside it are scored separately, like those made during it. No model could have foreseen them.
    - The remaining forecasts are reported in three groups and never averaged together: **before COVID** (months up to February 2020), **recovery** (April 2021 to March 2022, when "same month last year" was a COVID month) and **recent** (April 2022 onwards). Recent is the main result, because it is closest to what a planner faces now.
    - Months where a region's actual is partly an estimate (section 2) are not scored, because being close to an estimate says nothing about accuracy.
- **Harness:** `src/nhs_forecast/evaluation/backtest.py`. An origin is the last month a model may see. Each model gets a copy of the data up to its origin and returns monthly counts; incomplete forecasts, crossed intervals and panels that include test months are refused.

- **Why there are three groups** (changed 15 December 2026, **after** seeing the seasonal naive scores, and before any other model was run): these forecasts were first averaged as one "normal" group. Its 80% coverage of 82% to 88% looked good, but mixed intervals that were too narrow before COVID with ones that were far too wide after it.
- **Reading MASE after COVID:** its scale includes the COVID months, so for attendances it more than triples, and MASE falls without the forecasts getting better. Compare models with seasonal naive inside the same group, not with 1 and not between groups.

### Final test protocol

_Drafted 17 December 2026, before the test months were used by any model. The rolling design was agreed by Enock the same day._

- **Months:** December 2025 to November 2026, from the panel whose checksum is in `configs/default.yaml`.
- **Models:** only the final model for each target (section 5) and seasonal naive. Settings are fixed. Each model is refitted at every origin, as in the backtest.
- **Rolling origins:** one forecast from each month-end, November 2025 to October 2026. Later origins see earlier test months, as a planner would. Forecasts beyond November 2026 are dropped.
- **Number of forecasts for each area:** 12 at 1 month ahead, 10 at 3 months, 7 at 6 months and 1 at 12 months. With 8 areas that is 96, 80, 56 and 8. The 12-month scores are reported, but are too few to draw conclusions from.
- **England** is forecast directly, as one of the 8 areas.
- **Success criterion:** as in section 3, for each target: MASE below seasonal naive at both 3 and 6 months, and 80% coverage from 75% to 85% at both. The two parts are reported separately as well as together.
- **What to expect from coverage:** one year is too short to measure it well, because forecasts overlap and regions miss together. In 33 past 12-month windows, run the same way on the development data, coverage at 3 and 6 months ranged from 66% to 100% for the attendance model and 43% to 100% for the admissions model. The chosen models beat seasonal naive at both horizons in 31 of the 33 windows for each target, but coverage was in range at both horizons in only 2 (attendances) and 4 (admissions). Missing the full criterion is therefore the likely result, even if the models work as well as they did in the backtest. The criterion is not changed because of this. The backtest remains the better evidence on coverage.
- **One run:** `make evaluate` refuses to run if results exist or anything is uncommitted, and records the commit it used.
- **Afterwards:** the results are reported whatever they are, and no model, setting or rule is changed because of them. If a fault in the code is found, it is fixed and rerun, and both sets of results are reported with the reason.

**Result** (run once, 17 December 2026, at commit `fb2bd99`; all scores are in `reports/final_test_scores.csv`):

| Target | Model MASE, 3 / 6 months | Seasonal naive MASE | 80% coverage, 3 / 6 months | Meets the criterion? |
|---|---|---|---|---|
| Type 1 attendances | 0.38 / 0.43 | 0.59 / 0.68 | 81% / 80% | Yes |
| Emergency admissions | 0.26 / 0.35 | 0.47 / 0.46 | 90% / 93% | **No:** more accurate than seasonal naive, but its ranges were too wide |

**Known weakness, found after the test** (17 December 2026, while building the app): the attendance model forecasts April too low. At 3 and 6 months ahead, the average miss in April was -4.2% in the recent backtest and -5.1% in the final test. ETS and the same SARIMA with the COVID months dropped missed April by only about -1% in the backtest. The likely cause is that one dummy covers March to June 2020, although April fell far more than the other months (48% below 2019 in England, against 24% to 33%), so some of the drop is learned as seasonal. This has not been tested. The model is not changed, because the protocol does not allow it after the test. The app and the findings must say so.

## 5. Models

| # | Model | Why |
|---|---|---|
| 0 | Naive, seasonal naive | Baselines every forecast has to beat |
| 1 | ETS (Holt-Winters), per series | Standard method for monthly seasonal data |
| 2 | SARIMA, per series | Classical alternative with likelihood-based intervals |
| 3 | LightGBM, one model across all regions, with lag and calendar features | Learns across series. Intervals come from quantile regression or conformal residuals |
| 4 | Bottom-up England (sum of regions) vs direct England | A simple first step towards hierarchical reconciliation |

**Seasonal naive intervals** (agreed 15 December 2026, before the model was scored): a normal spread on the log of counts per day, sized by the root mean square of past year-on-year misses, separately for each region. Percentiles of past misses were the alternative, but the first origin has only 8 of them, too few for a 95% interval. The COVID months will widen these intervals, and the COVID comparison (section 4) will measure by how much.

**ETS** (agreed 16 December 2026, before the model was scored): level and seasonal effects, without a trend, on counts per day. Four versions are compared: with and without logs, and training on everything or dropping the COVID months. **Dropping means treating those months as missing**, using the state-space form of ETS in `statsmodels`, so their values have no effect. Filling them with estimates was rejected because the model would treat invented months as real, and training only on later data because early recent origins would have only a few months. ETS cannot take the COVID dummies (option b in section 4), so those are tested with SARIMA.

**SARIMA** (agreed 16 December 2026, before the model was scored): logs of counts per day, with a 12-month season. Six versions are compared on each target: the orders (1,0,0)(0,1,1) and (0,1,1)(0,1,1) from the notebook, each with the three COVID options in section 4: train on everything, add the dummies, or treat the COVID months as missing. In forecasts made during COVID, the dummies are 0 for every future month, because using the real phase dates would let the model see the future. This affects only the forecasts made during COVID, which are scored separately. About 1 fit in 10 stops before it converges, so a second, slower search continues from there and the better fit is kept. In a sample, this moved the worst forecast by 6.5%.

**LightGBM** (agreed 16 December 2026, before the model was scored): one model for all regions, with England as an eighth region. It predicts log counts per day relative to the region's average over the latest 12 months, from the region, the month, the horizon, the latest 3 months and the same month last year.

- **COVID:** those months are treated as missing, which LightGBM accepts.
- **Scored from April 2021 origins onwards,** because there is too little data before then. This covers every recent and recovery forecast, so comparisons inside those groups stay fair.
- **Settings:** small trees, fixed in advance. There is too little data to tune on.
- **Intervals:** the latest 12 months with data are held back, and the size of the misses on them sets the width at each horizon. The model is then refitted on everything. Quantile regression was rejected because a 95% range depends on rare extremes, and there are too few here. At long horizons the held-back misses may be slightly too small, because the model has already learned from some months between the origin and the forecast month.

**England, directly or as the sum of its regions** (agreed 17 December 2026, before the sum was scored; the direct England scores had already been seen): every model is compared both ways, on the same months and with England's own MASE scale.

- **Range for the sum:** the regions' lower and upper limits are added up. This assumes that regions always miss together, so the range is somewhat too wide. In the recent backtest, the average correlation between regions' misses was 0.43 to 0.84 at 3 and 6 months, for four of the stronger models. Treating regions as independent would be far too narrow, and estimating the correlation from past misses would be more complex, with few misses outside COVID for the early recent origins.
- **Decision rule:** England is forecast directly by default, because its range comes straight from the model. The sum is used only if its MASE is at least 5% lower at both 3 and 6 months on the recent group, for the model chosen for that target. The 5% is a judgement, to avoid switching on noise.
- **Consequence:** direct England forecasts do not add up exactly from the regional ones, so the app must say so.

**Final models** (chosen by Enock, 17 December 2026, from the backtest and before the final test):

| Target | Model | MASE, 3 / 6 months | 80% coverage, 3 / 6 months | Meets the success criterion? |
|---|---|---|---|---|
| Emergency admissions | ETS on logs, COVID months dropped (`ets_log_drop`) | 0.31 / 0.39 | 78% / 80% | Yes |
| Type 1 attendances | SARIMA (0,1,1)(0,1,1) with COVID dummies (`sarima_011_dummies`) | 0.33 / 0.31 | 90% / 90% | **No:** its ranges are too wide |

Scores are for the recent group, across all 8 geographies. England is forecast directly for both targets, because neither model meets the 5% rule above.

For attendances, only SARIMA (1,0,0) with the COVID months dropped meets the criterion, but at 6 months it barely beats seasonal naive (0.412 against 0.413). The chosen model is clearly more accurate, and for winter planning a range that is slightly too wide is safer than one that is too narrow, like that of ETS (72% at 3 months). The findings must say that it missed the coverage target in the backtest. With 12 versions compared, some of each model's lead may be luck.

The libraries are `statsmodels` and `lightgbm`. The plan avoids AutoML and all-in-one forecasting frameworks, so that each step can be explained.

## 6. Deliverables

- A reproducible pipeline: `make data`, then `make backtest`, then `make evaluate`
- An EDA notebook covering seasonality, trend, the COVID shock and differences between regions
- A backtest report: MASE by horizon, model and region, and interval coverage
- A **Streamlit app**: choose a region and a target, then see the history, the 12-month forecast with intervals, and the backtest accuracy
- Model card, `findings.md` for a planning lead, and the README

## 7. Who writes what

Agreed 14 Dec 2026: **Enock writes the core analysis and model code.** Claude sets up the scaffolding, writes specs and failing tests, and reviews pull requests. Commit history records who wrote each part. Commits that Claude helped write carry a `Co-Authored-By` line, and Enock's own commits do not.

| Step | Work | Writes it | Est. h |
|---|---|---|---|
| 0 | Scaffold, design (this document) | Claude | 1 |
| 1 | Download provider files, build the regional panel, region and merger mapping, data checks | Claude writes the downloader and, at Enock's request (changed 14 and 15 Dec 2026), the data checks and the filling of missing returns; **Enock reviews** | 3 |
| 2 | EDA notebook | Claude writes it, at Enock's request (changed 15 Dec 2026); **Enock reviews** | 3 |
| 3 | Backtest harness; MASE, coverage and interval score | Claude writes the harness, the tests and, at Enock's request (changed 15 Dec 2026), the metrics; **Enock reviews** | 2 |
| 4 | Baselines, ETS, SARIMA, COVID comparison | **Enock**, against an interface spec and tests; Claude writes seasonal naive, ETS and SARIMA, at Enock's request (changed 15 and 16 Dec 2026), and **Enock reviews** them | 5 |
| 5 | LightGBM global model with intervals; bottom-up vs direct | **Enock**; Claude writes the LightGBM model and the England comparison, at Enock's request (changed 16 and 17 Dec 2026), and **Enock reviews** them | 4 |
| 6 | Commit the test protocol, then run the final test once | Claude drafts the protocol, writes the code and runs the test once, at Enock's request (changed 17 Dec 2026); **Enock reviews** them | 1 |
| 7 | Streamlit app | Claude, with Enock's review | 3 |
| 8 | Findings, model card, README | **Enock** drafts; Claude edits. Claude drafts the findings and the README's remaining sections, at Enock's request (changed 26 Dec 2026), and **Enock reviews** them | 3 |
| | **Total** | | **≈ 25** |

## 8. Risks

| Risk | Mitigation |
|---|---|
| File URLs carry random suffixes and change each month | Scrape the year index pages for links, and keep a manifest of URLs with checksums |
| Trust mergers break provider-level continuity | Forecast at region level only. Providers are just summed into regions, so only the region mapping matters |
| Older files are `.xls` rather than CSV | Read both formats, and check totals against the national workbook |
| Only 138 months, with a 13-month shock in the middle | Keep models simple. Report uncertainty, and do not claim more than the data supports |
| Azure for Students may end with the course | Host the Streamlit app on Streamlit Community Cloud (free). Deployment needs approval |
