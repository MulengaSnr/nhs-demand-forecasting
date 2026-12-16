"""Exponential smoothing (ETS), one model per region."""

from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.exponential_smoothing import ExponentialSmoothing

from nhs_forecast.evaluation.backtest import FORECAST_COLUMNS, LEVELS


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

    It is fitted to counts per day, then converted back to monthly counts. With
    logs, the point forecast is therefore the median. The state-space form of
    ETS is used because it accepts missing months, and "concentrated" starting
    values because they also work at the first origin, with only 20 months.

    The intervals allow for random variation but not for uncertainty in the
    fitted parameters, so they may be slightly narrow when history is short.

    Args:
        history: monthly counts, months as rows and regions as columns. Do not
            change it in place.
        horizon: months to forecast.
        drop: first and last month to treat as missing, as ``"YYYY-MM"``. The
            model carries its level across the gap, so their values have no
            effect. Months after the end of ``history`` are ignored.
        log: True makes the seasonal effects percentages (multiplicative), and
            False makes them patients per day (additive).

    Returns:
        One row per region and horizon, with the columns in
        ``nhs_forecast.evaluation.backtest.FORECAST_COLUMNS``.
    """
    series = history.div(history.index.days_in_month, axis=0)
    if log:
        series = np.log(series)
    if drop is not None:
        series.loc[drop[0] : drop[1]] = np.nan

    months = pd.period_range(history.index[-1] + 1, periods=horizon, freq="M")

    def to_counts(values: np.ndarray) -> np.ndarray:
        """Undo the logs and the division by days."""
        return (np.exp(values) if log else values) * months.days_in_month.to_numpy()

    frames = []
    for region in series:
        model = ExponentialSmoothing(
            series[region], seasonal=12, initialization_method="concentrated"
        )
        forecast = model.fit(disp=False).get_forecast(horizon)
        frame = pd.DataFrame({"region": region, "horizon": range(1, horizon + 1)})
        frame["point"] = to_counts(forecast.predicted_mean.to_numpy())
        for level in LEVELS:
            bounds = forecast.conf_int(alpha=1 - level / 100).to_numpy()
            frame[f"lower_{level}"] = to_counts(bounds[:, 0])
            frame[f"upper_{level}"] = to_counts(bounds[:, 1])
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)[FORECAST_COLUMNS]
