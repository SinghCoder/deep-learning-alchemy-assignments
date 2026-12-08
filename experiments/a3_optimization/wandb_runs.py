"""Fetch logged curves from W&B for plotting.

    from experiments.a3_optimization.wandb_runs import load_runs
    runs = load_runs("a3-river-valley", keys=("val_loss", "val_ema0.99_loss", "learning_rate"))
    for run in runs:
        steps, losses = run["history"]["val_loss"]
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Protocol, TypedDict, cast

import numpy as np
import wandb
from numpy.typing import NDArray

from utils import WANDB_ENTITY, WANDB_PROJECT

DEFAULT_KEYS = ("train_loss", "val_loss", "learning_rate")


class HistoryRun(Protocol):
    """W&B run fields needed to retrieve run metadata and history."""

    name: str  # Stable display name used to select the newest run.
    state: str  # W&B lifecycle state.
    created_at: str  # Creation timestamp used to order matching runs.
    url: str  # Browser URL for the run.
    config: Mapping[str, object]  # Logged hyperparameter values.

    def scan_history(self, *, keys: list[str]) -> Iterable[Mapping[str, object]]: ...


class LoadedRun(TypedDict):
    """One selected run and its requested metric series."""

    name: str  # W&B run name.
    state: str  # W&B lifecycle state.
    url: str  # Browser URL for the run.
    config: dict[str, object]  # Logged hyperparameter values.
    history: dict[str, tuple[NDArray[np.int64], NDArray[np.float64]]]  # Step/value arrays.


def load_runs(
    tag: str,
    keys: tuple[str, ...] = DEFAULT_KEYS,
    *,
    finished_only: bool = False,
) -> list[LoadedRun]:
    """Latest W&B run per run name with this tag; history maps key -> (steps, values)."""
    api = wandb.Api()
    latest: dict[str, HistoryRun] = {}
    runs: Iterable[HistoryRun] = api.runs(
        f"{WANDB_ENTITY}/{WANDB_PROJECT}", filters={"tags": {"$in": [tag]}}
    )
    for run in runs:
        if finished_only and run.state != "finished":
            continue
        if run.name not in latest or run.created_at > latest[run.name].created_at:
            latest[run.name] = run
    loaded: list[LoadedRun] = []
    for name, run in sorted(latest.items()):
        history: dict[str, tuple[NDArray[np.int64], NDArray[np.float64]]] = {}
        for key in keys:
            rows = [row for row in run.scan_history(keys=["optimizer_step", key])]
            steps = np.array([cast(int, row["optimizer_step"]) + 1 for row in rows], dtype=np.int64)
            values = np.array([cast(float, row[key]) for row in rows], dtype=np.float64)
            history[key] = (steps, values)
        loaded.append({
            "name": name,
            "state": run.state,
            "url": run.url,
            "config": dict(run.config),
            "history": history,
        })
    return loaded
