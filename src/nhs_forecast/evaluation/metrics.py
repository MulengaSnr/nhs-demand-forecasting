"""Forecast metrics.

All inputs are array-like of equal length unless stated otherwise. Each
function returns one number as a float.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def seasonal_naive_scale(history: ArrayLike, season: int = 12) -> float:
    """Average error of "same month last year" within the training data.

    This is the yardstick that MASE divides by::

        scale = mean(|y[t] - y[t - season]|)    for every t >= season

    Args:
        history: one series of training counts, oldest first.
        season: months in a season.

    Raises:
        ValueError: if there are not more than ``season`` values, or if the
            scale is 0, because dividing by it would be meaningless.
    """
    y = np.asarray(history, dtype=float)
    if len(y) <= season:
        raise ValueError(f"need more than {season} values, got {len(y)}")
    scale = float(np.mean(np.abs(y[season:] - y[:-season])))
    if scale == 0:
        raise ValueError("the series repeats exactly each season, so the scale is 0")
    return scale


def mase(actual: ArrayLike, point: ArrayLike, scale: ArrayLike) -> float:
    """Mean absolute scaled error.

    ::

        MASE = mean(|actual - point| / scale)

    Below 1 means smaller errors than the in-sample seasonal naive.

    Args:
        actual: observed counts.
        point: point forecasts.
        scale: one number, or one per forecast. Forecasts from different
            regions and origins have different scales, so divide before
            taking the mean.
    """
    actual, point, scale = (np.asarray(x, dtype=float) for x in (actual, point, scale))
    return float(np.mean(np.abs(actual - point) / scale))


def coverage(actual: ArrayLike, lower: ArrayLike, upper: ArrayLike) -> float:
    """Share of actuals inside their interval, from 0 to 1.

    An actual exactly on a bound counts as inside.
    """
    actual, lower, upper = (np.asarray(x, dtype=float) for x in (actual, lower, upper))
    return float(np.mean((actual >= lower) & (actual <= upper)))


def interval_score(
    actual: ArrayLike,
    lower: ArrayLike,
    upper: ArrayLike,
    level: int,
    scale: ArrayLike = 1.0,
) -> float:
    """Mean interval (Winkler) score. Lower is better.

    It rewards narrow intervals and penalises misses. With
    ``alpha = 1 - level / 100``, each forecast scores::

        (upper - lower)
        + (2 / alpha) * (lower - actual)    if actual < lower
        + (2 / alpha) * (actual - upper)    if actual > upper

    Divide each score by its scale, then take the mean.

    Args:
        actual: observed counts.
        lower: lower bounds.
        upper: upper bounds.
        level: interval level in percent, such as 80 or 95.
        scale: one number, or one per forecast, as in ``mase``.
    """
    actual, lower, upper = (np.asarray(x, dtype=float) for x in (actual, lower, upper))
    alpha = 1 - level / 100
    below = np.maximum(lower - actual, 0)
    above = np.maximum(actual - upper, 0)
    score = (upper - lower) + (2 / alpha) * (below + above)
    return float(np.mean(score / np.asarray(scale, dtype=float)))
