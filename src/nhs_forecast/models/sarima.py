"""Seasonal ARIMA, SARIMA (step 4, for Enock to write).

Replace ``raise NotImplementedError`` until the tests pass::

    uv run pytest tests/test_sarima.py --no-cov
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd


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

    For each region:

    1. Convert to counts per day and take logs.
    2. If ``drop`` is given, set those months to missing, as in ``ets``.
    3. If ``phases`` is given, build one column per phase: 1 in its months and 0
       elsewhere. Leave out phases that have not started by the end of
       ``history``, because nothing can be learned about them.
    4. Fit ``statsmodels.tsa.statespace.sarimax.SARIMAX`` with ``exog`` set to
       those columns (or None), and ``seasonal_order=(0, 1, 1, 12)``. Leave
       ``trend`` out: growth before COVID has not resumed. Use
       ``.fit(disp=False, maxiter=200)``. A few fits stop before they fully
       converge; use their forecasts anyway.
    5. ``.get_forecast(horizon, exog=...)`` needs the columns for the future
       months too. Make them all 0: the effect of COVID is assumed to end
       straight away, because a planner could not know when a phase would end.
    6. Undo the logs, then multiply by the days in each forecast month.

    Args:
        history: monthly counts, months as rows and regions as columns. Do not
            change it in place.
        horizon: months to forecast.
        order: the non-seasonal (p, d, q).
        drop: first and last month to treat as missing, as ``"YYYY-MM"``.
        phases: first and last month of each COVID phase, as ``"YYYY-MM"``.

    Returns:
        One row per region and horizon, with the columns in
        ``nhs_forecast.evaluation.backtest.FORECAST_COLUMNS``.

    Raises:
        ValueError: if both ``drop`` and ``phases`` are given. They are two
            answers to the same problem.
    """
    raise NotImplementedError("TODO (Enock): sarima")
