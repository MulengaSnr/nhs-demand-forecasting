"""Exponential smoothing, ETS (step 4, for Enock to write).

Replace ``raise NotImplementedError`` until the tests pass::

    uv run pytest tests/test_ets.py --no-cov
"""

from __future__ import annotations

import pandas as pd


def ets(
    history: pd.DataFrame,
    horizon: int,
    *,
    drop: tuple[str, str] | None = None,
    log: bool = True,
) -> pd.DataFrame:
    """Forecast each region with its own exponential smoothing model.

    The model tracks a level and 12 seasonal effects. Each new month nudges
    them, and the data decide how strongly. There is no trend, because growth
    before COVID has not resumed (``notebooks/01_eda.ipynb``, section 8).

    For each region:

    1. Convert to counts per day, then take logs if ``log`` is True.
    2. If ``drop`` is given, set those months to missing (``np.nan``). The model
       carries its level across the gap, so their values have no effect.
    3. Fit ``statsmodels.tsa.statespace.exponential_smoothing
       .ExponentialSmoothing`` with ``seasonal=12`` and
       ``initialization_method="concentrated"``, which also works at the first
       origin, where there are only 20 months. ``.fit(disp=False)`` keeps it
       quiet.
    4. ``.get_forecast(horizon)`` has the point forecasts in
       ``.predicted_mean`` and the bounds in ``.conf_int(alpha=...)``, where
       ``alpha = 1 - level / 100``.
    5. Undo the logs, then multiply by the days in each forecast month.

    Args:
        history: monthly counts, months as rows and regions as columns. Do not
            change it in place.
        horizon: months to forecast.
        drop: first and last month to treat as missing, as ``"YYYY-MM"``. Months
            after the end of ``history`` are ignored.
        log: True makes the seasonal effects percentages (multiplicative), and
            False makes them patients per day (additive).

    Returns:
        One row per region and horizon, with the columns in
        ``nhs_forecast.evaluation.backtest.FORECAST_COLUMNS``.
    """
    raise NotImplementedError("TODO (Enock): ets")
