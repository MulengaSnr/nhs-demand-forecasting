"""Map every provider-month to one of the 7 current NHS England regions.

Region labels changed twice in the data: 4 commissioning regions until 2017,
then sub-regional teams, then the 7 regions created in April 2019 (shown in
these files from April 2019). Labels before then cannot be translated by name,
because the boundaries moved.

So each provider is mapped by its code:

1. A provider reporting under a current label keeps the region from its most
   recent current-label month.
2. A provider that merged before then takes its successor's region, from
   ``configs/trust_successors.csv``.
3. Anything left is ``UNMAPPED``. The panel builder refuses to continue if an
   unmapped provider has any Type 1 activity.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

REGIONS = [
    "EAST OF ENGLAND",
    "LONDON",
    "MIDLANDS",
    "NORTH EAST AND YORKSHIRE",
    "NORTH WEST",
    "SOUTH EAST",
    "SOUTH WEST",
]
UNMAPPED = "UNMAPPED"
_CURRENT = re.compile(rf"^NHS ENGLAND ({'|'.join(REGIONS)})(?: \(.*\))?$")


def current_region(label: str | None) -> str | None:
    """Return the current region named by a published label, if it names one.

    ``"NHS ENGLAND NORTH WEST (GREATER MANCHESTER)"`` gives ``"NORTH WEST"``;
    old labels such as ``"NHS ENGLAND NORTH (GREATER MANCHESTER)"`` give None.
    """
    if label is None or pd.isna(label):
        return None
    match = _CURRENT.match(label)
    return match.group(1) if match else None


def load_successors(path: Path) -> dict[str, str]:
    """Read the predecessor-to-successor trust code lookup."""
    table = pd.read_csv(path, dtype="string")
    return dict(zip(table["predecessor_code"], table["successor_code"], strict=True))


def provider_regions(df: pd.DataFrame, successors: dict[str, str]) -> pd.Series:
    """Return one current region per ``org_code``.

    Args:
        df: provider-month table from ``parse.read_all``.
        successors: predecessor code to successor code.
    """
    labelled = df.assign(region=df["region_published"].map(current_region))
    labelled = labelled.dropna(subset=["region"]).sort_values("period")
    latest = labelled.groupby("org_code")["region"].last()

    mapping = {}
    for code in df["org_code"].unique():
        target = code
        seen = set()
        while target not in latest.index and target in successors:
            if target in seen:
                raise ValueError(f"Successor loop at {target}")
            seen.add(target)
            target = successors[target]
        mapping[code] = latest.get(target, UNMAPPED)
    return pd.Series(mapping, name="region").rename_axis("org_code")


def assign_regions(df: pd.DataFrame, successors: dict[str, str]) -> pd.DataFrame:
    """Add a ``region`` column holding one of the 7 regions or ``UNMAPPED``."""
    return df.assign(region=df["org_code"].map(provider_regions(df, successors)))
