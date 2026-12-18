# Findings

_Written for an NHS England regional urgent and emergency care planning lead: what we found, how confident we are, and what to do next._

> **Outline for Enock to write up** (step 8 in `docs/DESIGN.md`: Enock drafts, Claude edits). Each section lists the points and numbers to use. Replace the bullets with your own sentences and delete this note. Sources are given in brackets so every figure can be checked.

## In one paragraph
_Write last. Three or four sentences: what was forecast, whether it beat "same month last year", how far ahead it can be trusted, and the one weakness a planner must know about._

## Key findings

### 1. Both forecasts beat "same month last year" at 3 and 6 months ahead
- Final test, December 2025 to November 2026, run once on 17 December 2026 (`reports/final_test_scores.csv`). MASE, lower is better:

  | Measure | Model, 3 / 6 months | Same month last year, 3 / 6 months |
  |---|---|---|
  | Type 1 attendances | 0.38 / 0.43 | 0.59 / 0.68 |
  | Emergency admissions | 0.26 / 0.35 | 0.47 / 0.46 |

- The backtest showed the same: 0.33 / 0.31 for attendances and 0.31 / 0.39 for admissions (`docs/DESIGN.md`, section 5).
- _Explain MASE in plain words: a score of 0.4 means the forecast misses by about 40% as much as last year's figure would have._

### 2. The ranges are useful, but have been too wide or too narrow in different years
- Target for the 80% range: it should contain 75% to 85% of outcomes.
- **Attendances:** too wide in the backtest (90% / 90%), right in the final test (81% / 80%).
- **Admissions:** right in the backtest (78% / 80%), too wide in the final test (90% / 93%).
- The 95% ranges held 100% of outcomes at 3 and 6 months for both measures in the final test, so they are on the cautious side.
- Why this swings: one year is too short to measure coverage (section 4 of `DESIGN.md`: in 33 past one-year windows, coverage ranged from 66% to 100% for attendances and 43% to 100% for admissions). The backtest is the better evidence.
- _For a planner who plans to the top of the range: too wide means some over-provision, too narrow means being caught short. Say which you think matters more._
- The ranges are still much tighter than those of "same month last year": the interval score at 3 months is 1.71 against 5.10 for attendances, and 1.16 against 3.98 for admissions.

### 3. Attendances were forecast too low, most of all in April and in the autumn
- Average miss at 3 and 6 months ahead, all 8 areas, final test (`reports/final_test_forecasts.csv`, chosen models only): **2.3% too low** for attendances and 0.8% too low for admissions.
- By month (attendances): April 5.1% too low; September 4.6%, October 3.8% and November 5.0% too low. The other months ranged from 1.3% too low to 1.5% too high.
- **April** is a known weakness, probably caused by the COVID dummy (see `DESIGN.md`, end of section 4). The protocol does not allow changing the model after the test, so the app warns about it.
- **Autumn** has no tested explanation. _Say what this means for winter planning: the forecast for the start of winter ran about 5% low. Do not offer a cause unless you check one._
- England attendances: the app shows a warning, because the latest forecasts were 4.5% too low on average.

### 4. Results differ by region
- Attendances, MASE at 3 / 6 months: best in Midlands (0.17 / 0.14), worst in North East and Yorkshire (0.52 / 0.65) and London (0.49 / 0.60) (`reports/final_test_by_region.csv`).
- Admissions: best in North West (0.16 / 0.17); weakest at 6 months in Midlands (0.63) and East of England (0.54).
- Each region has only 10 forecasts at 3 months and 7 at 6 months in the final test, so treat these differences as a hint, not a ranking.

### 5. At 12 months ahead, the forecasts gain little or nothing over last year's figure
- Backtest, recent group, 12 months (352 forecasts each, `reports/backtest_scores.csv`): attendances 0.37 against 0.41 for last year's figure, with 88% of outcomes in the 80% range. Admissions 0.68 against 0.68, so no gain.
- Final test, 12 months: attendances 0.93 against 0.94, admissions 0.45 against 0.45. Only 8 forecasts each, so this is weak evidence either way. The backtest is the better evidence.
- Attendances at 12 months: the 80% range held only 2 of 8 outcomes (25%).
- _This matters because the app shows 12 months. Say how far ahead a planner should rely on it (the evidence supports 3 to 6 months)._

## Recommendations
_Suggested points; keep the ones you agree with._
- Use the forecasts for 3 to 6 months ahead, which matches when winter plans are committed. Treat months 7 to 12 as a rough guide.
- Plan to the upper end of the 80% range. Add a margin of about 5% for attendances in April and in the autumn, until the cause of the low forecasts is understood.
- Refit monthly as new data is published, and check the app's accuracy warning before each planning round.
- Next model work (a new design and a new test, not a change to this one): give the April 2020 drop its own dummy, and look for the cause of the autumn shortfall.

## Caveats and limitations
- About 138 months of data, with a 13-month COVID shock in the middle. One year of test data is too short to judge the ranges well.
- Demand only: it does not forecast 4-hour performance, which also depends on capacity.
- Monthly and regional: not daily, and not for single hospitals.
- Unbooked type 1 attendances only, so the definition stays the same over time. Published totals include booked appointments from August 2020.
- England is forecast directly, so it does not add up exactly from the regions.
- Some missing hospital returns in 2015 to 2017 were filled with estimates (`DESIGN.md`, section 2).
- 12 versions were compared to choose each model, so some of its lead in the backtest may be luck. The final test, run once, guards against this.
