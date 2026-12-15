"""Baseline forecasts that every other model has to beat."""

from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd

from nhs_forecast.evaluation.backtest import FORECAST_COLUMNS, LEVELS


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
    if not 1 <= horizon <= season:
        raise ValueError(f"horizon must be from 1 to {season}, got {horizon}")
    if len(history) <= season:
        raise ValueError(f"need more than {season} months, got {len(history)}")

    per_day = history.div(history.index.days_in_month, axis=0)
    log_rate = np.log(per_day)
    misses = (log_rate - log_rate.shift(season)).iloc[season:]
    spread = np.sqrt((misses**2).mean())

    frames = []
    for h in range(1, horizon + 1):
        month = history.index[-1] + h
        point = per_day.loc[month - season] * month.days_in_month
        frame = pd.DataFrame({"horizon": h, "point": point})
        for level in LEVELS:
            z = NormalDist().inv_cdf(0.5 + level / 200)
            frame[f"lower_{level}"] = point * np.exp(-z * spread)
            frame[f"upper_{level}"] = point * np.exp(z * spread)
        frames.append(frame)
    forecasts = pd.concat(frames).rename_axis("region").reset_index()
    return forecasts[FORECAST_COLUMNS]
