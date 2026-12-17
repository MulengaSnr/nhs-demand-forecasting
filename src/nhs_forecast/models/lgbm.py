"""LightGBM, one model for every region."""

from __future__ import annotations

import lightgbm
import numpy as np
import pandas as pd
from pandas.api.typing import SeriesGroupBy

from nhs_forecast.evaluation.backtest import FORECAST_COLUMNS, LEVELS

SEASON = 12
FEATURES = [
    "region",
    "month",
    "horizon",
    "latest_0",
    "latest_1",
    "latest_2",
    "last_year",
]
# Small trees, fixed before any scoring. There is too little data to tune on.
ROUNDS = 200
PARAMS = {
    "objective": "regression",
    "learning_rate": 0.05,
    "num_leaves": 8,
    "min_data_in_leaf": 20,
    "seed": 42,
    "deterministic": True,
    "num_threads": 1,
    "verbose": -1,
}


def build_examples(series: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Turn the series into a table with one row per forecast.

    There is a row for every region, origin and horizon from 1 to ``horizon``,
    for each origin with at least 12 months of history (itself included). Rows
    whose forecast month is after the end of ``series`` are kept, with a missing
    ``target``: they are the forecasts to make.

    For origin ``o`` and forecast month ``t = o + horizon``::

        level     = mean of the 12 months up to and including o, skipping gaps
        latest_0  = series[o]      - level
        latest_1  = series[o - 1]  - level
        latest_2  = series[o - 2]  - level
        last_year = series[t - 12] - level
        target    = series[t]      - level

    Everything except ``target`` uses only months up to ``o``.

    Args:
        series: log counts per day, months as rows and regions as columns.
            Missing months (``np.nan``) are allowed, and stay missing in the
            features. LightGBM accepts them.
        horizon: longest horizon, from 1 to 12.

    Returns:
        Columns ``region`` (as a pandas category), ``origin``, ``period`` (the
        forecast month), ``horizon``, ``month`` (1 to 12, of the forecast
        month), ``level``, the features above and ``target``.

    Raises:
        ValueError: if ``horizon`` is more than 12, because "last year" would be
            after the origin.
    """
    if not 1 <= horizon <= SEASON:
        raise ValueError(f"horizon must be from 1 to {SEASON}, got {horizon}")

    origins = series.index[SEASON - 1 :]
    levels = series.rolling(SEASON, min_periods=1).mean().loc[origins]

    def relative(months: pd.PeriodIndex) -> np.ndarray:
        """Each region's values in ``months``, relative to its level."""
        return (series.reindex(months).to_numpy() - levels.to_numpy()).ravel()

    regions = pd.Categorical(
        np.tile(series.columns, len(origins)), categories=series.columns
    )
    tables = []
    for h in range(1, horizon + 1):
        periods = origins + h
        table = pd.DataFrame(
            {
                "region": regions,
                "origin": origins.repeat(series.shape[1]),
                "period": periods.repeat(series.shape[1]),
                "horizon": h,
                "month": periods.month.repeat(series.shape[1]),
                "level": levels.to_numpy().ravel(),
                "latest_0": relative(origins),
                "latest_1": relative(origins - 1),
                "latest_2": relative(origins - 2),
                "last_year": relative(periods - SEASON),
                "target": relative(periods),
            }
        )
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def train(examples: pd.DataFrame) -> lightgbm.Booster:
    """Fit the model to examples that have a target."""
    data = lightgbm.Dataset(examples[FEATURES], label=examples["target"])
    return lightgbm.train(PARAMS, data, ROUNDS)


def past_misses(known: pd.DataFrame, held_back: pd.PeriodIndex) -> SeriesGroupBy:
    """Group absolute misses, on months the model was not trained on, by horizon.

    The model is trained on forecast months before ``held_back``, then predicts
    the months in it. At long horizons it has learned from some months between
    the origin and the forecast month, which a real forecast could not, so these
    misses may be slightly too small.
    """
    model = train(known[known["period"] < held_back[0]])
    test = known[known["period"].isin(held_back)]
    misses = (test["target"] - model.predict(test[FEATURES])).abs()
    return misses.groupby(test["horizon"])


def lgbm(
    history: pd.DataFrame, horizon: int, *, drop: tuple[str, str] | None = None
) -> pd.DataFrame:
    """Forecast every region with one LightGBM model.

    The intervals are as wide as the model's past misses. The latest 12 months
    with data are held back, and for each horizon the 80% half width is the 80%
    quantile of the absolute misses on them, across all regions (and likewise
    for 95%). The model is then refitted on everything to make the forecasts.

    Args:
        history: monthly counts, months as rows and regions as columns. Do not
            change it in place.
        horizon: months to forecast, from 1 to 12.
        drop: first and last month to treat as missing, as ``"YYYY-MM"``.

    Returns:
        One row per region and horizon, with the columns in
        ``nhs_forecast.evaluation.backtest.FORECAST_COLUMNS``.
    """
    series = np.log(history.div(history.index.days_in_month, axis=0))
    if drop is not None:
        series.loc[drop[0] : drop[1]] = np.nan

    examples = build_examples(series, horizon)
    known = examples[examples["target"].notna()]
    wanted = examples[examples["origin"] == history.index[-1]]

    misses = past_misses(known, series.dropna(how="all").index[-SEASON:])
    centre = wanted["level"] + train(known).predict(wanted[FEATURES])
    days = wanted["period"].dt.days_in_month

    forecasts = wanted[["region", "horizon"]].astype({"region": str})
    forecasts["point"] = np.exp(centre) * days
    for level in LEVELS:
        half_width = wanted["horizon"].map(misses.quantile(level / 100))
        forecasts[f"lower_{level}"] = np.exp(centre - half_width) * days
        forecasts[f"upper_{level}"] = np.exp(centre + half_width) * days
    return forecasts[FORECAST_COLUMNS].reset_index(drop=True)
