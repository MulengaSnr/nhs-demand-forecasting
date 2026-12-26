# Findings

_Written for an NHS England regional urgent and emergency care planning lead: what we found, how confident we are, and what to do next._

> **Draft by Claude, 26 December 2026, for Enock to review** (step 8 in `docs/DESIGN.md`). Every figure comes from the file named in brackets. Delete this note once reviewed.

## In one paragraph
We forecast monthly type 1 A&E attendances and emergency admissions for England and its 7 regions, 12 months ahead, with ranges. In a year of data held back until the end and tested once, both forecasts were clearly more accurate than "same month last year" at 3 and 6 months ahead, which is when winter plans are committed. Beyond 6 months they add little, so months 7 to 12 are a rough guide only. The weakness a planner must know about: attendance forecasts ran about 5% too low in April and in the autumn of the test year, so plans built on them should sit towards the top of the range.

## Key findings

### 1. Both forecasts beat "same month last year" at 3 and 6 months ahead
The final test covered December 2025 to November 2026 and was run once, on 17 December 2026, under rules written down beforehand (`reports/final_test_scores.csv`). The score used is MASE, where lower is better. A score of 0.4 means the forecast missed by about 40% as much as simply repeating last year's figure would have, measured over the past.

| Measure | Model, 3 / 6 months | Same month last year, 3 / 6 months |
|---|---|---|
| Type 1 attendances | 0.38 / 0.43 | 0.59 / 0.68 |
| Emergency admissions | 0.26 / 0.35 | 0.47 / 0.46 |

The models' misses were about a third smaller than last year's figure for attendances, and about a quarter to a half smaller for admissions. The backtest over the years before showed the same pattern: 0.33 / 0.31 for attendances and 0.31 / 0.39 for admissions (`docs/DESIGN.md`, section 5).

### 2. The ranges are useful, but were too wide in one period for each measure
An 80% range should contain about 80% of outcomes. The target set before modelling was 75% to 85%.

| Measure | Backtest, 3 / 6 months | Final test, 3 / 6 months |
|---|---|---|
| Attendances | 89% / 90%, too wide | 81% / 80%, on target |
| Admissions | 78% / 80%, on target | 90% / 93%, too wide |

The 95% ranges held every outcome at 3 and 6 months in the final test, for both measures, so they lean towards caution.

The swing between periods is expected. One year is too short to measure coverage well, because forecasts overlap and regions tend to miss together. In 33 past one-year windows, coverage ranged from 66% to 100% for attendances and from 43% to 100% for admissions (`docs/DESIGN.md`, section 4). The backtest, with 352 forecasts at each horizon, is the better evidence.

For a planner who plans to the top of the range, a range that is too wide means some over-provision: beds or rotas that turn out not to be needed. A range that is too narrow means being caught short in winter, which costs more. Erring on the wide side is the safer of the two failures, and it is the one these models showed.

The ranges are also much tighter than those of "same month last year", while still containing the outcomes. On the interval score, which rewards narrow ranges and penalises misses (lower is better), the models scored 1.71 against 5.10 for attendances at 3 months, and 1.16 against 3.98 for admissions.

### 3. Attendances were forecast too low, most of all in April and in the autumn
On average, at 3 and 6 months ahead across all 8 areas, attendance forecasts were **2.3% too low** and admission forecasts 0.8% too low (`reports/final_test_forecasts.csv`).

The attendance shortfall was concentrated in four months:

| Month | Average miss, attendances |
|---|---|
| April 2026 | 5.1% too low |
| September 2026 | 4.6% too low |
| October 2026 | 3.8% too low |
| November 2026 | 5.0% too low |
| The other six months | from 1.3% too low to 1.5% too high |

**April** is a known weakness. The backtest showed the same thing (4.2% too low), and the likely cause is how the model treats the first COVID wave: one adjustment covers March to June 2020, although April fell much further than the other months. This has not been tested. The rules of the final test do not allow the model to be changed afterwards, so the app warns about it instead.

**The autumn** has no tested explanation. "Same month last year" was even further off in those months (6.1% too low in September and 6.4% in November), so attendances in autumn 2026 were well above autumn 2025. The practical point for winter planning is that the forecast for the start of winter ran about 5% low.

The app checks each area's latest forecasts and warns when they have run more than 3% off. Over September to November 2026, attendance forecasts made 3 months ahead ran low in every area except the Midlands: by 4.5% for England and by up to 6.6% for London. Of the admission forecasts, only South East was flagged (4.2% too low).

### 4. Accuracy differs by region
MASE at 3 / 6 months in the final test (`reports/final_test_by_region.csv`):
- **Attendances:** best in the Midlands (0.17 / 0.14). Weakest in North East and Yorkshire (0.52 / 0.65) and London (0.49 / 0.60), where the model was barely better than last year's figure at 6 months (0.60 against 0.63).
- **Admissions:** best in the North West (0.16 / 0.17). Weakest at 6 months in the Midlands (0.63) and East of England (0.54), where last year's figure did better (0.49 and 0.45).

Each region has only 10 forecasts at 3 months and 7 at 6 months in the final test. Treat these differences as a hint of where to look, not as a ranking.

### 5. At 12 months ahead, the forecasts gain little or nothing over last year's figure
In the backtest's recent period (352 forecasts each, `reports/backtest_scores.csv`), at 12 months ahead:
- **Attendances:** 0.37 against 0.41 for last year's figure, a small gain, with 88% of outcomes in the 80% range.
- **Admissions:** 0.68 against 0.68, so no gain.

The final test agrees, but has only 8 forecasts at 12 months for each measure: attendances 0.93 against 0.94 and admissions 0.45 against 0.45. The attendance 80% range held only 2 of those 8 outcomes.

This matters because the app shows 12 months. The evidence supports relying on the forecasts out to about 6 months. Beyond that, they are no better than last year's figure plus judgement.

## Recommendations
1. **Use the forecasts for 3 to 6 months ahead,** which matches when winter plans are committed. Treat months 7 to 12 as a rough guide.
2. **Plan to the upper end of the 80% range.** Add a margin of about 5% for attendances in April and in the autumn until the cause of the low forecasts is understood.
3. **Refit monthly** as NHS England publishes new data, and check the app's accuracy warning before each planning round.
4. **Read regional differences with care.** A year of test data is too little to rank regions; regions that look weak here should be watched, not dropped.
5. **Next model work** needs a new design and a new test, not a change to this one: give the April 2020 drop its own adjustment, and look for the cause of the autumn shortfall.

## Caveats and limitations
- About 138 months of data, with a 13-month COVID shock in the middle. One year of test data is too short to judge the ranges well.
- Demand only: it does not forecast 4-hour performance, which also depends on capacity.
- Monthly and regional: not daily, and not for single hospitals.
- Unbooked type 1 attendances only, so the definition stays the same over time. Published totals include booked appointments from August 2020.
- NHS England publishes about 6 weeks after each month ends, so a "1 month ahead" forecast is in practice almost 2. This was not simulated.
- England is forecast directly, so it does not add up exactly from the regions.
- Some missing hospital returns in 2015 to 2017 were filled with estimates (`docs/DESIGN.md`, section 2).
- 12 versions were compared to choose each model, so some of its lead in the backtest may be luck. The final test, run once, guards against this.
