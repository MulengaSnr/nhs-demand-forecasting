"""Rolling-origin backtest, following ``docs/DESIGN.md``, section 4.

An *origin* is the last month a model may see. For each origin, the model gets
every month up to and including it, and forecasts the next 12. The training
window then grows by one month and the process repeats.

A model is any function with this shape (see ``Forecaster``)::

    def my_model(history, horizon):
        ...
        return forecasts

``history`` is one target as monthly counts: months as rows (``PeriodIndex``)
and geographies as columns, England included. ``forecasts`` has one row per
geography and horizon, with the columns in ``FORECAST_COLUMNS``. Everything is
in monthly counts, so a model that works on logs or per-day values must convert
back before returning.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Protocol

import pandas as pd

LEVELS = (80, 95)
BOUNDS = [f"{side}_{level}" for level in LEVELS for side in ("lower", "upper")]
FORECAST_COLUMNS = ["region", "horizon", "point", *BOUNDS]


class Forecaster(Protocol):
    """Anything that turns a history into forecasts."""

    def __call__(self, history: pd.DataFrame, horizon: int) -> pd.DataFrame:
        """Forecast ``horizon`` months after the last row of ``history``."""


def load_development(panel_path: Path, test_start: str) -> pd.DataFrame:
    """Read the panel without the held-out test months."""
    panel = pd.read_csv(panel_path)
    panel["period"] = pd.PeriodIndex(panel["period"], freq="M")
    return panel[panel["period"] < pd.Period(test_start, "M")].copy()


def to_wide(panel: pd.DataFrame, target: str) -> pd.DataFrame:
    """Return one target with months as rows and geographies as columns.

    Raises:
        ValueError: if a month or a value is missing.
    """
    wide = panel.pivot(index="period", columns="region", values=target)
    expected = pd.period_range(wide.index.min(), wide.index.max(), freq="M")
    if not wide.index.equals(expected) or wide.isna().any().any():
        raise ValueError(f"{target}: the panel has missing months or values")
    return wide


def origins(first: str, last_month: pd.Period) -> pd.PeriodIndex:
    """Every origin from ``first`` with at least one later month to score."""
    return pd.period_range(first, last_month - 1, freq="M")


def phase(origin: pd.Period, period: pd.Period, covid: tuple[str, str]) -> str:
    """Say how COVID affects a forecast, so that it can be scored separately.

    Args:
        origin: last month the model may see.
        period: month being forecast.
        covid: first and last month of the COVID period.

    Returns:
        One of five groups:

        - ``"covid_origin"``: made during the COVID period.
        - ``"covid_target"``: made before it, for a month inside it.
        - ``"before_covid"``: for a month before it.
        - ``"recovery"``: for the 12 months after it, when the same month last
          year was a COVID month.
        - ``"recent"``: for any later month. This is the main result.
    """
    start, end = (pd.Period(month, "M") for month in covid)
    if start <= origin <= end:
        return "covid_origin"
    if period < start:
        return "before_covid"
    if period <= end:
        return "covid_target"
    return "recovery" if period <= end + 12 else "recent"


def check_forecasts(forecasts: pd.DataFrame, regions: Iterable[str], horizon: int):
    """Raise a ValueError unless the forecasts are complete and consistent."""
    absent = [c for c in FORECAST_COLUMNS if c not in forecasts]
    if absent:
        raise ValueError(f"Forecasts lack columns: {absent}")
    wanted = {(r, h) for r in regions for h in range(1, horizon + 1)}
    given = list(zip(forecasts["region"], forecasts["horizon"], strict=True))
    if len(given) != len(set(given)) or set(given) != wanted:
        raise ValueError("Expected one forecast per region and horizon")
    if forecasts[FORECAST_COLUMNS].isna().any().any():
        raise ValueError("Forecasts contain missing values")
    nested = (
        (forecasts["lower_95"] <= forecasts["lower_80"])
        & (forecasts["lower_80"] <= forecasts["upper_80"])
        & (forecasts["upper_80"] <= forecasts["upper_95"])
    )
    if not nested.all():
        raise ValueError("Intervals must be ordered, with the 80% inside the 95%")


def run_backtest(
    model: Forecaster,
    panel: pd.DataFrame,
    target: str,
    *,
    first_origin: str,
    test_start: str,
    covid: tuple[str, str],
    horizon: int = 12,
) -> pd.DataFrame:
    """Run one model over every origin for one target.

    Near the end of the data an origin has fewer than ``horizon`` later months.
    The forecasts beyond the data are dropped, so long horizons have slightly
    fewer scores than short ones.

    Args:
        model: the function to test.
        panel: region-month panel without the test months.
        target: column to forecast.
        first_origin: first origin, as ``"YYYY-MM"``.
        test_start: first month of the test set, as ``"YYYY-MM"``.
        covid: first and last month of the COVID period.
        horizon: months to forecast from each origin.

    Returns:
        One row per region, origin and horizon: the forecast, the ``actual``
        count, the COVID ``phase``, and ``filled``, which is True if the actual
        is itself partly an estimate.

    Raises:
        ValueError: if the panel includes test months, or the model returns
            incomplete or inconsistent forecasts.
    """
    if panel["period"].max() >= pd.Period(test_start, "M"):
        raise ValueError("The panel includes test months: use load_development")
    wide = to_wide(panel, target)
    last = wide.index.max()

    runs = []
    for origin in origins(first_origin, last):
        # A copy, so that a model cannot change the data for later origins.
        history = wide.loc[:origin].copy()
        forecasts = model(history, horizon)
        check_forecasts(forecasts, wide.columns, horizon)
        runs.append(forecasts[FORECAST_COLUMNS].assign(origin=origin))

    out = pd.concat(runs, ignore_index=True)
    out["period"] = [o + h for o, h in zip(out["origin"], out["horizon"], strict=True)]
    out = out[out["period"] <= last]
    actual = panel[["region", "period", target]].rename(columns={target: "actual"})
    actual["filled"] = panel.get("filled", False)
    out = out.merge(actual, on=["region", "period"], how="left", validate="m:1")
    out["phase"] = [
        phase(o, p, covid) for o, p in zip(out["origin"], out["period"], strict=True)
    ]
    first = ["target", "region", "origin", "horizon", "period"]
    return out.assign(target=target)[
        [*first, "point", *BOUNDS, "actual", "filled", "phase"]
    ]
