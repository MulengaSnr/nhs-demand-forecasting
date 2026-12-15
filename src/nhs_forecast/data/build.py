"""Build the region-month panel: ``make data``.

Steps: download (or reuse) the monthly files, read them, map providers to the
7 current regions, fill the known missing returns, sum to region-months, add
England, and save ``data/processed/panel.csv``. The provider table, as published,
and the estimates used to fill it are saved alongside for checks.
"""

from __future__ import annotations

import argparse

import pandas as pd

from nhs_forecast.config import PROJECT_ROOT, load_config
from nhs_forecast.data.download import download_all
from nhs_forecast.data.fill import (
    apply_estimates,
    estimate_returns,
    load_missing_returns,
)
from nhs_forecast.data.parse import TARGETS, read_all
from nhs_forecast.data.regions import UNMAPPED, assign_regions, load_successors

ENGLAND = "ENGLAND"
SUCCESSORS = PROJECT_ROOT / "configs" / "trust_successors.csv"
MISSING_RETURNS = PROJECT_ROOT / "configs" / "missing_returns.csv"


def build_panel(providers: pd.DataFrame, tolerance: float = 0.001) -> pd.DataFrame:
    """Sum mapped providers to a long region-month panel, England included.

    Unmapped providers are dropped. A handful of minor-injury units that closed
    before 2019 have no current region; they report no Type 1 attendances, but
    occasionally a stray admission.

    Args:
        providers: provider-month table with a ``region`` column. If it has a
            ``filled`` column, the panel gets one too: True where any of the
            region's trusts was estimated that month.
        tolerance: largest share of any month's total, for either target,
            that unmapped providers may hold.

    Raises:
        ValueError: if unmapped providers exceed the tolerance in any month.
    """
    unmapped = providers["region"].eq(UNMAPPED)
    totals = providers.groupby("period")[TARGETS].sum()
    lost = providers[unmapped].groupby("period")[TARGETS].sum()
    share = lost.div(totals.loc[lost.index])
    if (share > tolerance).any().any():
        worst = share.max().to_dict()
        raise ValueError(f"Unmapped providers above tolerance: {worst}")
    if not lost.empty and lost.to_numpy().sum() > 0:
        print(f"Dropped from unmapped providers: {lost.sum().to_dict()}")

    mapped = providers[providers["region"].ne(UNMAPPED)]
    how = dict.fromkeys(TARGETS, "sum")
    if "filled" in mapped:
        how["filled"] = "any"
    regional = mapped.groupby(["period", "region"], as_index=False).agg(how)
    national = mapped.groupby("period", as_index=False).agg(how).assign(region=ENGLAND)
    panel = pd.concat([national, regional], ignore_index=True)
    return panel.sort_values(["region", "period"], ignore_index=True)


def main(argv: list[str] | None = None) -> None:
    """Download, parse and save the panel."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="re-download files")
    args = parser.parse_args(argv)

    cfg = load_config()
    raw = PROJECT_ROOT / cfg["paths"]["raw"]
    out = PROJECT_ROOT / cfg["paths"]["processed"]
    out.mkdir(parents=True, exist_ok=True)

    download_all(cfg["data"]["start"], cfg["data"]["end"], raw, refresh=args.refresh)
    providers = assign_regions(read_all(raw), load_successors(SUCCESSORS))
    providers.to_csv(out / "providers.csv", index=False)
    estimates = estimate_returns(providers, load_missing_returns(MISSING_RETURNS))
    estimates.to_csv(out / "filled_returns.csv", index=False)
    print(f"Filled {len(estimates)} missing or partial trust-months")
    panel = build_panel(apply_estimates(providers, estimates))
    panel.to_csv(out / "panel.csv", index=False)
    print(f"Saved {len(panel)} region-months to {out / 'panel.csv'}")


if __name__ == "__main__":
    main()
