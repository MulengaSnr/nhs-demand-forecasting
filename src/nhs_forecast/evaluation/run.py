"""Backtest every model on both targets and save the scores: ``make backtest``.

Writes to ``reports/``:

- ``backtest_scores.csv``: scores by model, target, COVID phase and horizon,
  across all geographies. The ``recent`` phase is the main result.
- ``backtest_by_region.csv``: the same for each geography.

Every individual forecast goes to ``data/processed/backtest_forecasts.csv``,
which is not committed. The held-out test months are never read into a model.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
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
from nhs_forecast.models.ets import ets
from nhs_forecast.models.sarima import sarima

GROUPS = ["model", "target", "phase", "horizon"]
SHOWN = ["before_covid", "recovery", "recent"]


def build_models(
    covid: tuple[str, str], phases: Sequence[tuple[str, str]]
) -> dict[str, Forecaster]:
    """Every model to compare, by name.

    ``all`` versions train on every month, ``drop`` versions treat the COVID
    months as missing, and ``dummies`` versions give each COVID phase its own
    effect. SARIMA names include the non-seasonal order.
    """
    models: dict[str, Forecaster] = {
        "seasonal_naive": seasonal_naive,
        "ets_log_all": ets,
        "ets_log_drop": partial(ets, drop=covid),
        "ets_additive_all": partial(ets, log=False),
        "ets_additive_drop": partial(ets, log=False, drop=covid),
    }
    for order in [(1, 0, 0), (0, 1, 1)]:
        name = "sarima_" + "".join(map(str, order))
        models[f"{name}_all"] = partial(sarima, order=order)
        models[f"{name}_drop"] = partial(sarima, order=order, drop=covid)
        models[f"{name}_dummies"] = partial(sarima, order=order, phases=phases)
    return models


def _backtest_one(
    job: tuple[str, Forecaster, str], panel: pd.DataFrame, cfg: Mapping[str, Any]
) -> pd.DataFrame:
    """Run one model on one target."""
    name, model, target = job
    results = run_backtest(
        model,
        panel,
        target,
        first_origin=cfg["backtest"]["first_origin"],
        test_start=cfg["test"]["start"],
        covid=tuple(cfg["covid_period"]),
        horizon=cfg["horizon_months"],
    )
    return add_scale(results, panel, target).assign(model=name)


def backtest_models(
    models: Mapping[str, Forecaster],
    panel: pd.DataFrame,
    cfg: Mapping[str, Any],
    workers: int = 1,
) -> pd.DataFrame:
    """Run each model on each target.

    Args:
        models: forecasting functions by name.
        panel: region-month panel without the test months.
        cfg: project configuration, as in ``configs/default.yaml``.
        workers: processes to use. The results do not depend on it.

    Returns:
        ``run_backtest`` output for every model and target, with ``model`` and
        ``scale`` columns.
    """
    jobs = [(name, model, t) for name, model in models.items() for t in cfg["targets"]]
    run = partial(_backtest_one, panel=panel, cfg=cfg)
    if workers == 1:
        runs = [run(job) for job in jobs]
    else:
        with ProcessPoolExecutor(workers) as pool:
            runs = list(pool.map(run, jobs))
    return pd.concat(runs, ignore_index=True)


def main() -> None:
    """Run the backtest and save the forecasts and scores."""
    cfg = load_config()
    processed = PROJECT_ROOT / cfg["paths"]["processed"]
    reports = PROJECT_ROOT / "reports"

    panel = load_development(processed / "panel.csv", cfg["test"]["start"])
    models = build_models(
        tuple(cfg["covid_period"]), [tuple(p) for p in cfg["covid_phases"]]
    )
    forecasts = backtest_models(models, panel, cfg, workers=os.cpu_count() or 1)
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
