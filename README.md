# nhs-demand-forecasting

Monthly forecasts of A&E attendances and emergency admissions for England and the 7 NHS regions, with prediction intervals and honest backtesting. Built on public NHS England statistics.

> **Status: in progress (step 7, the app).** The exploratory analysis is in [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb); start with its summary, section 8. See [`docs/DESIGN.md`](docs/DESIGN.md) for the plan, the evaluation protocol and the data issues it handles.

**Problem:** regional urgent and emergency care planners commit winter capacity months ahead. They need to know how much demand to expect, and how uncertain that estimate is.

## Data
NHS England, *A&E Attendances and Emergency Admissions*, monthly provider files, June 2015 to November 2026 (Open Government Licence v3.0). Aggregate counts only; no patient-level data. See [`data/README.md`](data/README.md).

## Run it
```bash
uv sync
make data         # download the NHS England files and build the panel
make backtest     # score the models on past data, saved in reports/
make forecast     # forecast the next 12 months for the app
make app          # open the app in a browser
make check        # lint + tests
```

## Next steps
Step 8: findings and model card.
