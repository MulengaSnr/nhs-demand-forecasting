"""Estimate the returns that three trusts did not make, or made only in part.

The method was agreed before any modelling (``docs/DESIGN.md``, section 2).
For each month listed in ``configs/missing_returns.csv`` and each target::

    estimate = trust's count per day in the same month a year later
               * rest of region this month / rest of region a year later

"Rest of region" leaves out every trust in the list, so one gap never affects
the estimate for another. Published figures are not overwritten: estimates are
kept in their own table and combined only when the panel is built.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from nhs_forecast.data.parse import TARGETS


def load_missing_returns(path: Path) -> pd.DataFrame:
    """Read the list of missing and part-reported trust-months."""
    return pd.read_csv(path, dtype="string")


def _days(period: str) -> int:
    return pd.Period(period, "M").days_in_month


def estimate_returns(providers: pd.DataFrame, missing: pd.DataFrame) -> pd.DataFrame:
    """Estimate both targets for every trust-month in ``missing``.

    Args:
        providers: published provider-month table with a ``region`` column.
        missing: ``org_code``, ``period`` and ``status`` for each gap.

    Returns:
        One row per gap: identifiers, the estimated targets, and the published
        values (0 if the trust is absent) in ``published_<target>`` columns.

    Raises:
        ValueError: if the trust has no usable figures a year later.
    """
    gaps = set(zip(missing["org_code"], missing["period"], strict=True))
    regions = providers.groupby("org_code")["region"].last()
    by_trust = providers.groupby(["org_code", "period"])[TARGETS].sum()
    others = providers[~providers["org_code"].isin(missing["org_code"])]
    rest = others.groupby(["region", "period"])[TARGETS].sum()

    rows = []
    for gap in missing.itertuples():
        code, period = gap.org_code, gap.period
        later = str(pd.Period(period, "M") + 12)
        if (code, later) in gaps or (code, later) not in by_trust.index:
            raise ValueError(f"No usable return for {code} in {later}")
        region = regions[code]
        # Days in the month cancel out of everything except leap Februaries.
        days_ratio = _days(period) / _days(later)
        change = (rest.loc[(region, period)] / _days(period)) / (
            rest.loc[(region, later)] / _days(later)
        )
        estimate = (by_trust.loc[(code, later)] * days_ratio * change).round()
        published = (
            by_trust.loc[(code, period)]
            if (code, period) in by_trust.index
            else pd.Series(0, index=TARGETS)
        )
        rows.append(
            {
                "period": period,
                "org_code": code,
                "org_name": gap.org_name,
                "region": region,
                "status": gap.status,
                **estimate.astype(int).to_dict(),
                **published.astype(int).add_prefix("published_").to_dict(),
            }
        )
    return pd.DataFrame(rows)


def apply_estimates(providers: pd.DataFrame, estimates: pd.DataFrame) -> pd.DataFrame:
    """Replace the listed trust-months with their estimates.

    Adds a ``filled`` column: True for estimated rows, False for published ones.
    """
    keys = pd.MultiIndex.from_frame(estimates[["org_code", "period"]])
    published = pd.MultiIndex.from_frame(providers[["org_code", "period"]])
    kept = providers[~published.isin(keys)].assign(filled=False)
    columns = ["period", "org_code", "org_name", "region", *TARGETS]
    filled = estimates[columns].assign(filled=True)
    return pd.concat([kept, filled], ignore_index=True)
