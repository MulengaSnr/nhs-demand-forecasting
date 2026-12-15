"""Turn backtest output into tables of scores."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from nhs_forecast.evaluation.backtest import LEVELS, to_wide
from nhs_forecast.evaluation.metrics import (
    coverage,
    interval_score,
    mase,
    seasonal_naive_scale,
)


def add_scale(results: pd.DataFrame, panel: pd.DataFrame, target: str) -> pd.DataFrame:
    """Add the MASE ``scale`` of each forecast's training data.

    The scale uses only months up to the forecast's origin, so it never draws
    on data the model could not see.
    """
    wide = to_wide(panel, target)
    pairs = results[["region", "origin"]].drop_duplicates()
    scales = [
        seasonal_naive_scale(wide.loc[:origin, region])
        for region, origin in pairs.itertuples(index=False)
    ]
    return results.merge(pairs.assign(scale=scales), on=["region", "origin"])


def summarise(
    results: pd.DataFrame, by: Sequence[str] = ("target", "phase", "horizon")
) -> pd.DataFrame:
    """Score each group of forecasts.

    Forecasts whose actual is partly an estimate are left out, because being
    close to an estimate says nothing about accuracy.

    Args:
        results: ``run_backtest`` output, after ``add_scale``.
        by: columns to group by. Keep ``phase`` unless you have already
            filtered on it, so that COVID months do not dominate the averages.
    """
    scored = results[~results["filled"].astype(bool)]
    rows = []
    for key, group in scored.groupby(list(by)):
        actual, scale = group["actual"], group["scale"]
        row = dict(zip(by, key, strict=True))
        row["forecasts"] = len(group)
        row["mase"] = mase(actual, group["point"], scale)
        for level in LEVELS:
            lower, upper = group[f"lower_{level}"], group[f"upper_{level}"]
            row[f"coverage_{level}"] = coverage(actual, lower, upper)
            row[f"interval_score_{level}"] = interval_score(
                actual, lower, upper, level, scale
            )
        rows.append(row)
    return pd.DataFrame(rows)
