"""Build the region-month panel: ``make data``.

Steps: download (or reuse) the monthly files, read them, map providers to the
7 current regions, sum to region-months, add England, and save
``data/processed/panel.csv`` plus the provider-level table for checks.
"""

from __future__ import annotations

import argparse

import pandas as pd

from nhs_forecast.config import PROJECT_ROOT, load_config
from nhs_forecast.data.download import download_all
from nhs_forecast.data.parse import TARGETS, read_all
from nhs_forecast.data.regions import UNMAPPED, assign_regions, load_successors

ENGLAND = "ENGLAND"
SUCCESSORS = PROJECT_ROOT / "configs" / "trust_successors.csv"


def build_panel(providers: pd.DataFrame, tolerance: float = 0.001) -> pd.DataFrame:
    """Sum mapped providers to a long region-month panel, England included.

    Unmapped providers are dropped. A handful of minor-injury units that closed
    before 2019 have no current region; they report no Type 1 attendances, but
    occasionally a stray admission.

    Args:
        providers: provider-month table with a ``region`` column.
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
    regional = mapped.groupby(["period", "region"], as_index=False)[TARGETS].sum()
    national = (
        mapped.groupby("period", as_index=False)[TARGETS].sum().assign(region=ENGLAND)
    )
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
    panel = build_panel(providers)
    panel.to_csv(out / "panel.csv", index=False)
    print(f"Saved {len(panel)} region-months to {out / 'panel.csv'}")


if __name__ == "__main__":
    main()
