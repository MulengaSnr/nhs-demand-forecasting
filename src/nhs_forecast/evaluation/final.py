"""Run the final test, once: ``make evaluate``.

The rules are in ``docs/DESIGN.md``, section 4. The chosen model for each target
and seasonal naive forecast the held-out test months, in the same rolling way as
the backtest. It refuses to run twice, or with uncommitted changes.

Writes to ``reports/``:

- ``final_test_scores.csv``: scores by target, model and horizon.
- ``final_test_by_region.csv``: the same for each geography.
- ``final_test_forecasts.csv``: every forecast.
- ``final_test_run.json``: the commit and data used, and the verdicts.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from nhs_forecast.config import PROJECT_ROOT, load_config
from nhs_forecast.evaluation.backtest import load_development
from nhs_forecast.evaluation.run import backtest_models, build_models
from nhs_forecast.evaluation.score import summarise

BASELINE = "seasonal_naive"
CRITERION_HORIZONS = [3, 6]
COVERAGE_RANGE = (0.75, 0.85)


def final_forecasts(
    panel: pd.DataFrame, cfg: Mapping[str, Any], start: str, end: str
) -> pd.DataFrame:
    """Forecast the months from ``start`` to ``end``, one origin at a time.

    The first origin is the month before ``start`` and the last is the month
    before ``end``. Each origin sees every month up to and including itself, so
    later ones see earlier test months, as a planner would.

    Args:
        panel: region-month panel. Months after ``end`` are ignored.
        cfg: project configuration, with a model for each target in
            ``final_models``.
        start: first month to forecast, as ``"YYYY-MM"``.
        end: last month to forecast.

    Raises:
        ValueError: if the panel stops before ``end``.
    """
    first, last = pd.Period(start, "M"), pd.Period(end, "M")
    panel = panel[panel["period"] <= last]
    if panel["period"].max() != last:
        raise ValueError(f"The panel stops before {end}")

    models = build_models(
        tuple(cfg["covid_period"]), [tuple(p) for p in cfg["covid_phases"]]
    )
    runs = []
    for target, name in cfg["final_models"].items():
        settings = {
            **cfg,
            "targets": [target],
            "backtest": {"first_origin": str(first - 1)},
            "test": {"start": str(last + 1)},
        }
        chosen = {n: models[n] for n in [name, BASELINE]}
        runs.append(backtest_models(chosen, panel, settings))
    return pd.concat(runs, ignore_index=True)


def verdicts(scores: pd.DataFrame, final_models: Mapping[str, str]) -> dict[str, Any]:
    """Apply the success criterion to each target.

    Returns:
        For each target, the model and whether it ``beats_seasonal_naive`` on
        MASE at both 3 and 6 months, has ``coverage_in_range`` at both, and
        ``meets_criterion``, which needs both.
    """
    table = scores.set_index(["target", "model", "horizon"])
    out = {}
    for target, name in final_models.items():
        model = table.loc[(target, name)].loc[CRITERION_HORIZONS]
        baseline = table.loc[(target, BASELINE)].loc[CRITERION_HORIZONS]
        beats = bool((model["mase"] < baseline["mase"]).all())
        covered = bool(model["coverage_80"].between(*COVERAGE_RANGE).all())
        out[target] = {
            "model": name,
            "beats_seasonal_naive": beats,
            "coverage_in_range": covered,
            "meets_criterion": beats and covered,
        }
    return out


def refuse_second_run(reports: Path) -> None:
    """Raise a RuntimeError if any final test results exist."""
    found = sorted(p.name for p in reports.glob("final_test_*"))
    if found:
        raise RuntimeError(f"The final test has already been run: {found}")


def committed_version(root: Path) -> str:
    """Return the current commit, refusing if anything is uncommitted."""

    def git(*args: str) -> str:
        done = subprocess.run(
            ["git", *args], cwd=root, check=True, capture_output=True, text=True
        )
        return done.stdout.strip()

    if git("status", "--porcelain"):
        raise RuntimeError("Commit everything before running the final test")
    return git("rev-parse", "HEAD")


def main() -> None:
    """Run the final test and save the results."""
    cfg = load_config()
    reports = PROJECT_ROOT / "reports"
    refuse_second_run(reports)
    commit = committed_version(PROJECT_ROOT)

    path = PROJECT_ROOT / cfg["paths"]["processed"] / "panel.csv"
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    if checksum != cfg["test"]["panel_sha256"]:
        raise RuntimeError("The panel is not the one named in configs/default.yaml")

    start, end = cfg["test"]["start"], cfg["data"]["end"]
    panel = load_development(path, str(pd.Period(end, "M") + 1))
    forecasts = final_forecasts(panel, cfg, start, end)
    reported = forecasts[forecasts["horizon"].isin(cfg["report_horizons"])]
    scores = summarise(reported, by=["target", "model", "horizon"])
    by_region = summarise(reported, by=["target", "model", "region", "horizon"])
    result = {
        "commit": commit,
        "panel_sha256": checksum,
        "test_months": [start, end],
        "verdicts": verdicts(scores, cfg["final_models"]),
    }

    forecasts.to_csv(reports / "final_test_forecasts.csv", index=False)
    scores.round(4).to_csv(reports / "final_test_scores.csv", index=False)
    by_region.round(4).to_csv(reports / "final_test_by_region.csv", index=False)
    text = json.dumps(result, indent=2)
    (reports / "final_test_run.json").write_text(text + "\n")
    print(scores.round(2).to_string(index=False))
    print(text)


if __name__ == "__main__":
    main()
