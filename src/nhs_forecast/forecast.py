"""Forecast the next 12 months for the app: ``make forecast``.

Fits the final model for each target (``docs/DESIGN.md``, section 5) to every
month of data, test months included. The models and their settings are those
that were tested. Writes to ``app/data/``, which is committed because the app is
hosted without the raw data:

- ``history.csv``: the region-month panel.
- ``forecast.csv``: the forecasts, by target, region and month.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from nhs_forecast.config import PROJECT_ROOT, load_config
from nhs_forecast.evaluation.backtest import (
    BOUNDS,
    FORECAST_COLUMNS,
    check_forecasts,
    load_development,
    to_wide,
)
from nhs_forecast.evaluation.run import build_models

APP_DATA = PROJECT_ROOT / "app" / "data"
VALUES = ["point", *BOUNDS]


def next_year(panel: pd.DataFrame, cfg: Mapping[str, Any]) -> pd.DataFrame:
    """Forecast the 12 months after the panel with each target's final model.

    Returns:
        Columns ``target``, ``period`` and those in ``FORECAST_COLUMNS``.
    """
    models = build_models(
        tuple(cfg["covid_period"]), [tuple(p) for p in cfg["covid_phases"]]
    )
    horizon = cfg["horizon_months"]
    tables = []
    for target, name in cfg["final_models"].items():
        history = to_wide(panel, target)
        forecasts = models[name](history, horizon)
        check_forecasts(forecasts, history.columns, horizon)
        last = history.index[-1]
        periods = [last + h for h in forecasts["horizon"]]
        tables.append(forecasts[FORECAST_COLUMNS].assign(target=target, period=periods))
    out = pd.concat(tables, ignore_index=True)
    return out[["target", "period", *FORECAST_COLUMNS]]


def main() -> None:
    """Save the history and the forecasts for the app."""
    cfg = load_config()
    path = PROJECT_ROOT / cfg["paths"]["processed"] / "panel.csv"
    panel = load_development(path, str(pd.Period(cfg["data"]["end"], "M") + 1))
    APP_DATA.mkdir(parents=True, exist_ok=True)
    panel.to_csv(APP_DATA / "history.csv", index=False)
    forecasts = next_year(panel, cfg)
    forecasts[VALUES] = forecasts[VALUES].round(1)
    forecasts.to_csv(APP_DATA / "forecast.csv", index=False)
    print(f"Saved {len(forecasts)} forecasts to {APP_DATA}")


if __name__ == "__main__":
    main()
