"""Find and download NHS England monthly A&E provider files.

File names on the NHS England site carry random suffixes and change when a
month is revised, so files are found by their link text ("Monthly A&E
<Month> <Year>") on the yearly index pages, not by URL pattern.

Every download is recorded in a manifest (URL, SHA-256, size, time), so a
rebuild can show exactly which published files it used.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

INDEX_URL = (
    "https://www.england.nhs.uk/statistics/statistical-work-areas/"
    "ae-waiting-times-and-activity/"
)
USER_AGENT = "nhs-demand-forecasting/0.1 (research; python-requests)"
REQUEST_PAUSE_S = 1.0

_MONTHS = (
    "January|February|March|April|May|June|July|August|September|October|"
    "November|December"
)
_LINK_TEXT = re.compile(rf"^\s*Monthly A&E ({_MONTHS}) (\d{{4}})\b")
_YEAR_PAGE = re.compile(r"ae-attendances-and-emergency-admissions-\d{4}-\d{2}")


@dataclass(frozen=True)
class FileLink:
    """One monthly provider file linked from a year page."""

    period: str  # "YYYY-MM"
    fmt: str  # "csv" or "xls"
    url: str
    text: str


def find_year_pages(index_html: str) -> list[str]:
    """Return the URLs of the yearly A&E pages linked from the index page."""
    soup = BeautifulSoup(index_html, "html.parser")
    urls = {
        a["href"]
        for a in soup.find_all("a", href=True)
        if _YEAR_PAGE.search(a["href"]) and "weekly" not in a["href"]
    }
    return sorted(urls)


def parse_file_links(year_html: str) -> list[FileLink]:
    """Return the monthly provider files linked from one year page.

    Quarterly files, ECDS files and mapping files are ignored: only links
    whose text starts "Monthly A&E <Month> <Year>" are kept.
    """
    soup = BeautifulSoup(year_html, "html.parser")
    links = []
    for a in soup.find_all("a", href=True):
        text = a.get_text(" ", strip=True)
        match = _LINK_TEXT.match(text)
        if not match:
            continue
        ext = Path(a["href"].split("?")[0]).suffix.lower()
        if ext == ".csv":
            fmt = "csv"
        elif ext in {".xls", ".xlsx"}:
            fmt = "xls"
        else:
            continue
        period = pd.Period(f"{match.group(1)} {match.group(2)}", freq="M")
        links.append(FileLink(str(period), fmt, a["href"], text))
    return links


def select_files(links: list[FileLink], start: str, end: str) -> list[FileLink]:
    """Choose one file per month between start and end (inclusive).

    A CSV is preferred because its layout is stable; a spreadsheet is used
    only for months without one. If a month is linked twice in the same
    format, the first link on the page wins (pages list the latest first).

    Raises:
        ValueError: if any month in the range has no file.
    """
    chosen: dict[str, FileLink] = {}
    for link in links:
        if not start <= link.period <= end:
            continue
        current = chosen.get(link.period)
        if current is None or (current.fmt == "xls" and link.fmt == "csv"):
            chosen[link.period] = link
    wanted = [str(p) for p in pd.period_range(start, end, freq="M")]
    missing = [p for p in wanted if p not in chosen]
    if missing:
        raise ValueError(f"No monthly file found for: {', '.join(missing)}")
    return [chosen[p] for p in wanted]


def _get(session: requests.Session, url: str) -> requests.Response:
    response = session.get(url, timeout=60)
    response.raise_for_status()
    time.sleep(REQUEST_PAUSE_S)
    return response


def discover(session: requests.Session, start: str, end: str) -> list[FileLink]:
    """Scrape the index and year pages and choose one file per month."""
    index_html = _get(session, INDEX_URL).text
    links: list[FileLink] = []
    for page in find_year_pages(index_html):
        links.extend(parse_file_links(_get(session, page).text))
    return select_files(links, start, end)


def local_name(link: FileLink) -> str:
    """Stable local file name for a link, e.g. ``2016-01.xls``."""
    suffix = Path(link.url.split("?")[0]).suffix.lower()
    return f"{link.period}{suffix}"


def download_all(
    start: str, end: str, raw_dir: Path, *, refresh: bool = False
) -> pd.DataFrame:
    """Download one file per month into raw_dir and write a manifest.

    Files already on disk are kept unless refresh is True. The manifest,
    ``raw_dir / "manifest.json"``, lists each file's source URL and checksum.

    Returns:
        The manifest as a DataFrame, one row per month.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    entries = []
    for link in discover(session, start, end):
        path = raw_dir / local_name(link)
        if refresh or not path.exists():
            path.write_bytes(_get(session, link.url).content)
        data = path.read_bytes()
        entries.append(
            {
                **asdict(link),
                "file": path.name,
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "checked_at": datetime.now(UTC).isoformat(timespec="seconds"),
            }
        )
    (raw_dir / "manifest.json").write_text(json.dumps(entries, indent=2))
    return pd.DataFrame(entries)
