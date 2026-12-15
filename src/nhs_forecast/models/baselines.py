"""Baseline forecasts (step 4, for Enock to write).

Replace ``raise NotImplementedError`` until the tests pass::

    uv run pytest tests/test_baselines.py --no-cov
"""

from __future__ import annotations

import pandas as pd


def seasonal_naive(
    history: pd.DataFrame, horizon: int, season: int = 12
) -> pd.DataFrame:
    """Forecast each month as the same month last year, per day.

    **Point forecast.** Work in counts per day, so that a leap-year February
    compares fairly, then convert back to a monthly count::

        point = y[same month last year] / its days * days in the forecast month

    **Intervals.** Judge the spread from how far the method missed in the past.
    With ``x = log(count per day)``, for each region::

        d[t]  = x[t] - x[t - season]        for every t >= season
        s     = sqrt(mean(d ** 2))
        lower = point * exp(-z * s)
        upper = point * exp(+z * s)

    ``z`` is the standard normal quantile that leaves half of the misses on
    each side: about 1.28 for 80% and 1.96 for 95%. ``s`` is measured around 0
    and not around the mean of ``d``, because this method predicts no growth,
    so growth it failed to predict counts as error. The same ``s`` serves
    horizons 1 to 12, since each looks back exactly one season.

    Useful pieces: ``history.index.days_in_month``, ``DataFrame.shift``,
    ``pd.period_range`` and ``statistics.NormalDist().inv_cdf``.

    Args:
        history: monthly counts, months as rows and regions as columns. Do not
            change it in place.
        horizon: months to forecast, from 1 to ``season``.
        season: months in a season.

    Returns:
        One row per region and horizon, with the columns in
        ``nhs_forecast.evaluation.backtest.FORECAST_COLUMNS``.

    Raises:
        ValueError: if ``horizon`` is more than ``season``, or ``history`` has
            no more than ``season`` months, so there is no past miss to learn
            from.
    """
    raise NotImplementedError("TODO (Enock): seasonal_naive")
