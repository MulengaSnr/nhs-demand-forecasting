"""Compare two ways of forecasting England: directly, or by adding up regions."""

from __future__ import annotations

import pandas as pd

from nhs_forecast.evaluation.backtest import BOUNDS
from nhs_forecast.evaluation.score import summarise

ENGLAND = "ENGLAND"
KEYS = ["model", "target", "origin", "horizon", "period"]
VALUES = ["point", *BOUNDS]


def add_up_regions(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Forecast England as the sum of its regions.

    The limits are added up as well as the central forecasts. That is exact only
    if every region misses in the same direction at the same time, so the ranges
    are somewhat too wide.

    Args:
        forecasts: backtest output with ``model`` and ``scale`` columns, for
            England and every region.

    Returns:
        The England rows, with the forecast and limits replaced by the sums. The
        actual, the phase and the MASE scale are England's own, so the scores
        can be compared with the direct forecasts.

    Raises:
        ValueError: if a region is missing from any forecast, or the regions'
            actuals do not add up to England's.
    """
    is_england = forecasts["region"] == ENGLAND
    direct = forecasts[is_england].set_index(KEYS)
    regions = forecasts[~is_england]
    grouped = regions.groupby(KEYS)
    sums = grouped[[*VALUES, "actual"]].sum()

    complete = grouped["region"].nunique().eq(regions["region"].nunique()).all()
    if not complete or set(sums.index) != set(direct.index):
        raise ValueError("Every forecast needs England and all of its regions")
    sums = sums.loc[direct.index]
    if not sums["actual"].eq(direct["actual"]).all():
        raise ValueError("The regions do not add up to England")

    return direct.assign(**{c: sums[c] for c in VALUES}).reset_index()


def compare_england(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Score both ways of forecasting England, for every model.

    Returns:
        ``summarise`` output by model, target, phase, horizon and ``method``,
        which is ``"direct"`` or ``"sum_of_regions"``.
    """
    direct = forecasts[forecasts["region"] == ENGLAND]
    both = pd.concat(
        [
            direct.assign(method="direct"),
            add_up_regions(forecasts).assign(method="sum_of_regions"),
        ],
        ignore_index=True,
    )
    return summarise(both, by=["model", "target", "phase", "horizon", "method"])
