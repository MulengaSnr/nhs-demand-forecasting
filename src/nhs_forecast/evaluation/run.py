"""Backtest every model on both targets and save the scores: ``make backtest``.

Writes to ``reports/``:

- ``backtest_scores.csv``: scores by model, target, COVID phase and horizon,
  across all geographies. The ``recent`` phase is the main result.
- ``backtest_by_region.csv``: the same for each geography.

Every individual forecast goes to ``data/processed/backtest_forecasts.csv``,
which is not committed. The held-out test months are never read into a model.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from nhs_forecast.config import PROJECT_ROOT, load_config
from nhs_forecast.evaluation.backtest import (
    Forecaster,
    load_development,
    run_backtest,
)
from nhs_forecast.evaluation.score import add_scale, summarise
from nhs_forecast.models.baselines import seasonal_naive

MODELS: dict[str, Forecaster] = {"seasonal_naive": seasonal_naive}
GROUPS = ["model", "target", "phase", "horizon"]
SHOWN = ["before_covid", "recovery", "recent"]


def backtest_models(
    models: Mapping[str, Forecaster], panel: pd.DataFrame, cfg: Mapping[str, Any]
) -> pd.DataFrame:
    """Run each model on each target.

    Args:
        models: forecasting functions by name.
        panel: region-month panel without the test months.
        cfg: project configuration, as in ``configs/default.yaml``.

    Returns:
        ``run_backtest`` output for every model and target, with ``model`` and
        ``scale`` columns.
    """
    runs = []
    for name, model in models.items():
        for target in cfg["targets"]:
            results = run_backtest(
                model,
                panel,
                target,
                first_origin=cfg["backtest"]["first_origin"],
                test_start=cfg["test"]["start"],
                covid=tuple(cfg["covid_period"]),
                horizon=cfg["horizon_months"],
            )
            runs.append(add_scale(results, panel, target).assign(model=name))
    return pd.concat(runs, ignore_index=True)


def main() -> None:
    """Run the backtest and save the forecasts and scores."""
    cfg = load_config()
    processed = PROJECT_ROOT / cfg["paths"]["processed"]
    reports = PROJECT_ROOT / "reports"

    panel = load_development(processed / "panel.csv", cfg["test"]["start"])
    forecasts = backtest_models(MODELS, panel, cfg)
    forecasts.to_csv(processed / "backtest_forecasts.csv", index=False)

    reported = forecasts[forecasts["horizon"].isin(cfg["report_horizons"])]
    scores = summarise(reported, by=GROUPS)
    by_region = summarise(reported, by=[*GROUPS[:2], "region", *GROUPS[2:]])
    scores.round(4).to_csv(reports / "backtest_scores.csv", index=False)
    by_region.round(4).to_csv(reports / "backtest_by_region.csv", index=False)

    shown = scores[scores["phase"].isin(SHOWN)]
    print(shown.round(2).to_string(index=False))
    print(f"Saved scores for {len(forecasts)} forecasts to {reports}")


if __name__ == "__main__":
    main()
