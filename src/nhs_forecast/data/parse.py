"""Read monthly A&E provider files into one tidy provider-month table.

Two layouts are published:

* **CSV** (April 2018 onwards, except July 2021): one row per provider plus a
  ``TOTAL`` row, which is dropped. ``A&E attendances Type 1`` already excludes
  booked appointments, which have their own columns.
* **Spreadsheet** (June 2015 to March 2018, and July 2021): banner rows, then a
  two-row header whose second row starts with ``Code``. The first data row is
  the England total, which is dropped. From August 2020 the ``Non-Booked Data``
  sheet is used, so the definition matches the CSVs. Before then there were no
  booked appointments, so every Type 1 attendance counts as unbooked.

Output columns: ``period`` (``YYYY-MM``), ``org_code``, ``org_name``,
``region_published``, ``type1_attendances_unbooked`` and
``type1_emergency_admissions``.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import pandas as pd

TARGETS = ["type1_attendances_unbooked", "type1_emergency_admissions"]
COLUMNS = ["period", "org_code", "org_name", "region_published", *TARGETS]

_CSV_COLUMNS = {
    "Org Code": "org_code",
    "Org name": "org_name",
    "Parent Org": "region_published",
    "A&E attendances Type 1": "type1_attendances_unbooked",
    "Emergency admissions via A&E - Type 1": "type1_emergency_admissions",
}
_XLS_SHEETS = ("Non-Booked Data", "Provider Level Data", "A&E Data")
_XLS_ATTENDANCE_GROUP = "A&E attendances"
_XLS_ATTENDANCE_LABEL = "Type 1 Departments - Major A&E"
_XLS_ADMISSION_LABEL = "Emergency Admissions via Type 1 A&E"


def _clean_text(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip().str.replace(r"\s+", " ", regex=True)


def _finish(df: pd.DataFrame, period: str) -> pd.DataFrame:
    df = df.assign(period=period)
    for col in ("org_code", "org_name", "region_published"):
        df[col] = _clean_text(df[col])
    df["region_published"] = df["region_published"].str.upper()
    df["org_code"] = df["org_code"].str.upper()
    for col in TARGETS:
        df[col] = pd.to_numeric(df[col], errors="raise").round().astype("int64")
    return df[COLUMNS].reset_index(drop=True)


def read_csv_file(path: Path, period: str) -> pd.DataFrame:
    """Read one monthly CSV, dropping its TOTAL row."""
    raw = pd.read_csv(path, dtype={"Org Code": "string"})
    # Before April 2020 the count columns start "Number of "; some files
    # also carry a byte-order mark or stray spaces.
    raw.columns = [
        re.sub(r"^Number of ", "", c.lstrip("\ufeff").strip()) for c in raw.columns
    ]
    missing = set(_CSV_COLUMNS) - set(raw.columns)
    if missing:
        raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
    df = raw.rename(columns=_CSV_COLUMNS)[list(_CSV_COLUMNS.values())]
    is_total = df["org_code"].str.strip().str.upper().eq("TOTAL")
    return _finish(df[~is_total], period)


def _pick_sheet(sheet_names: list[str]) -> str:
    for name in _XLS_SHEETS:
        if name in sheet_names:
            return name
    raise ValueError(f"No provider sheet among {sheet_names}")


def read_xls_file(path: Path, period: str) -> pd.DataFrame:
    """Read one monthly provider spreadsheet, dropping its England row."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # xlrd deprecation notice
        with pd.ExcelFile(path) as book:
            sheet = _pick_sheet(book.sheet_names)
            if period >= "2020-08" and sheet != "Non-Booked Data":
                raise ValueError(f"{path.name}: no Non-Booked sheet after Aug 2020")
            grid = pd.read_excel(book, sheet_name=sheet, header=None)

    header_rows = grid.index[_clean_text(grid[1]).eq("Code")]
    if len(header_rows) != 1:
        raise ValueError(f"{path.name}: expected one 'Code' header row")
    h = int(header_rows[0])
    groups = _clean_text(grid.iloc[h - 1]).ffill().fillna("")
    labels = _clean_text(grid.iloc[h]).fillna("")

    def column(group: str | None, label: str) -> int:
        hits = [
            i
            for i in range(grid.shape[1])
            if labels.iloc[i] == label and (group is None or groups.iloc[i] == group)
        ]
        if len(hits) != 1:
            raise ValueError(f"{path.name}: found {len(hits)} '{label}' columns")
        return hits[0]

    picks = {
        "org_code": column(None, "Code"),
        "region_published": column(None, "Region"),
        "org_name": column(None, "Name"),
        "type1_attendances_unbooked": column(
            _XLS_ATTENDANCE_GROUP, _XLS_ATTENDANCE_LABEL
        ),
        "type1_emergency_admissions": column(None, _XLS_ADMISSION_LABEL),
    }
    body = grid.iloc[h + 1 :, list(picks.values())]
    body.columns = list(picks)
    code = _clean_text(body["org_code"])
    body = body[code.notna() & code.ne("-") & code.ne("")]
    body = body.fillna({t: 0 for t in TARGETS})
    return _finish(body, period)


def read_month(path: Path, period: str) -> pd.DataFrame:
    """Read one monthly file of either layout."""
    if path.suffix.lower() == ".csv":
        return read_csv_file(path, period)
    return read_xls_file(path, period)


def read_all(raw_dir: Path) -> pd.DataFrame:
    """Read every file listed in ``raw_dir/manifest.json`` into one table."""
    manifest = pd.read_json(raw_dir / "manifest.json")
    frames = [read_month(raw_dir / r.file, r.period) for r in manifest.itertuples()]
    return pd.concat(frames, ignore_index=True)
