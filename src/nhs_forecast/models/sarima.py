"""Seasonal ARIMA (SARIMA), one model per region."""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning, EstimationWarning
from statsmodels.tsa.statespace.sarimax import SARIMAX, SARIMAXResults

from nhs_forecast.evaluation.backtest import FORECAST_COLUMNS, LEVELS


def phase_dummies(
    months: pd.PeriodIndex, phases: Sequence[tuple[str, str]]
) -> pd.DataFrame | None:
    """Return one column per COVID phase: 1 in its months and 0 elsewhere.

    Phases that start after the last month are left out, because nothing can be
    learned about them yet. Returns None if no phase has started.
    """
    columns = {}
    for first, last in phases:
        if pd.Period(first, "M") <= months[-1]:
            inside = (months >= pd.Period(first, "M")) & (
                months <= pd.Period(last, "M")
            )
            columns[f"covid_{first}"] = inside.astype(float)
    return pd.DataFrame(columns, index=months) if columns else None


def fit_model(model: SARIMAX, maxiter: int = 200) -> SARIMAXResults:
    """Fit by maximum likelihood, searching again if the first search stops early.

    The usual search stops early in about 1 fit in 10, which can move a forecast
    by several percent. A slower search (Nelder-Mead) then continues from where
    it stopped, and whichever fit has the higher likelihood is kept.
    """
    with warnings.catch_warnings():
        # Harmless: the search starts from zeros when its first guess fails.
        warnings.simplefilter("ignore", EstimationWarning)
        # Handled below.
        warnings.simplefilter("ignore", ConvergenceWarning)
        first = model.fit(disp=False, maxiter=maxiter)
        if first.mle_retvals["converged"]:
            return first
        second = model.fit(
            start_params=first.params, method="nm", maxiter=4000, disp=False
        )
        third = model.fit(start_params=second.params, disp=False, maxiter=500)
    return max(first, second, third, key=lambda fitted: fitted.llf)


def sarima(
    history: pd.DataFrame,
    horizon: int,
    *,
    order: tuple[int, int, int] = (0, 1, 1),
    drop: tuple[str, str] | None = None,
    phases: Sequence[tuple[str, str]] | None = None,
) -> pd.DataFrame:
    """Forecast each region with its own SARIMA model of log counts per day.

    The seasonal part is always (0,1,1) with a 12-month season: compare each
    month with the same month last year, and smooth out one-off surprises.
    ``order`` sets how the model uses the most recent months.

    There is no trend term, because growth before COVID has not resumed
    (``notebooks/01_eda.ipynb``, section 8). Because of the logs, the point
    forecast is the median.

    Args:
        history: monthly counts, months as rows and regions as columns. Do not
            change it in place.
        horizon: months to forecast.
        order: the non-seasonal (p, d, q).
        drop: first and last month to treat as missing, as ``"YYYY-MM"``.
        phases: first and last month of each COVID phase, as ``"YYYY-MM"``. Each
            gets its own dummy. The dummies are 0 in every forecast month, even
            in forecasts made during COVID, because a planner could not know
            when a phase would end.

    Returns:
        One row per region and horizon, with the columns in
        ``nhs_forecast.evaluation.backtest.FORECAST_COLUMNS``.

    Raises:
        ValueError: if both ``drop`` and ``phases`` are given. They are two
            answers to the same problem.
    """
    if drop is not None and phases is not None:
        raise ValueError("Use drop or phases, not both")

    series = np.log(history.div(history.index.days_in_month, axis=0))
    if drop is not None:
        series.loc[drop[0] : drop[1]] = np.nan
    dummies = None if phases is None else phase_dummies(history.index, phases)
    future = None if dummies is None else np.zeros((horizon, dummies.shape[1]))

    months = pd.period_range(history.index[-1] + 1, periods=horizon, freq="M")
    days = months.days_in_month.to_numpy()

    frames = []
    for region in series:
        model = SARIMAX(
            series[region], exog=dummies, order=order, seasonal_order=(0, 1, 1, 12)
        )
        fitted = fit_model(model)
        forecast = fitted.get_forecast(horizon, exog=future)
        frame = pd.DataFrame({"region": region, "horizon": range(1, horizon + 1)})
        frame["point"] = np.exp(forecast.predicted_mean.to_numpy()) * days
        for level in LEVELS:
            bounds = forecast.conf_int(alpha=1 - level / 100).to_numpy()
            frame[f"lower_{level}"] = np.exp(bounds[:, 0]) * days
            frame[f"upper_{level}"] = np.exp(bounds[:, 1]) * days
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)[FORECAST_COLUMNS]
